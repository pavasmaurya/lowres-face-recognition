"""
train_lora.py
Stage 2: Plain LoRA finetuning on TinyFace.
Uses swin_256new (swin_models.py) — single LoRA branch, NO alpha/IQA.
"""
import os
import sys

# ── Path setup ────────────────────────────────────────────────────────────────
# _HERE  = finetune_lora_swinb/          (local files, highest priority)
# _PETAL = sibling PETALface/ directory  (fallback for losses, heads, utils)
#
# IMPORTANT: local dir is inserted at position 0 (takes priority).
#            PETALface is appended at the END (fallback only).
#            Path is derived from __file__ so it works regardless of symlinks.
_HERE  = os.path.dirname(os.path.abspath(__file__))
_PETAL = os.path.join(os.path.dirname(_HERE), 'PETALface')

if _HERE not in sys.path:
    sys.path.insert(0, _HERE)          # local first
if os.path.isdir(_PETAL) and _PETAL not in sys.path:
    sys.path.append(_PETAL)            # PETALface as fallback
# ─────────────────────────────────────────────────────────────────────────────

import logging
from datetime import datetime

import numpy as np
np.bool   = np.bool_
np.object = object

import torch
import config
from backbones import get_model
from heads import get_head
from dataset.dataset import get_dataloader
from losses import CombinedMarginLoss
from lr_scheduler import PolynomialLRWarmup
from torch import distributed
from torch.distributed import destroy_process_group
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from utils.utils_callbacks import CallBackLogging, CallBackVerification
from utils.utils_distributed_sampler import setup_seed
from utils.utils_logging import AverageMeter, init_logging
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import fp16_compress_hook

assert torch.__version__ >= "1.12.0"

rank       = int(os.environ["RANK"])
local_rank = int(os.environ["LOCAL_RANK"])
world_size = int(os.environ["WORLD_SIZE"])
distributed.init_process_group("nccl")


def main(args):
    setup_seed(seed=args.seed, cuda_deterministic=False)
    torch.cuda.set_device(local_rank)
    os.makedirs(args.output, exist_ok=True)
    init_logging(rank, args.output)

    summary_writer = (SummaryWriter(log_dir=os.path.join(args.output, "tensorboard"))
                      if rank == 0 else None)

    wandb_logger = None
    if args.using_wandb:
        import wandb
        try:
            wandb.login(key=args.wandb_key)
        except Exception as e:
            print(f"WandB login error: {e}")
        run_name = datetime.now().strftime("%y%m%d_%H%M") + f"_GPU{rank}"
        run_name = (run_name if args.suffix_run_name is None
                    else run_name + f"_{args.suffix_run_name}")
        try:
            wandb_logger = (wandb.init(
                entity=args.wandb_entity, project=args.wandb_project,
                sync_tensorboard=True, resume=args.wandb_resume,
                name=run_name, notes=args.notes)
                if rank == 0 or args.wandb_log_all else None)
            if wandb_logger:
                wandb_logger.config.update(args)
        except Exception as e:
            print(f"WandB init error: {e}")

    train_loader = get_dataloader(
        args.rec, local_rank, args.batch_size, args.image_size,
        args.dali, args.dali_aug, args.seed, args.num_workers)

    backbone = get_model(
        'swin_256new', dropout=0.0, fp16=args.fp16,
        num_features=args.embedding_size,
        r=args.lora_rank, scale=args.lora_scale,
        use_lora=args.use_lora).cuda()

    backbone = torch.nn.parallel.DistributedDataParallel(
        module=backbone, broadcast_buffers=False, device_ids=[local_rank],
        bucket_cap_mb=16, find_unused_parameters=False)
    backbone.register_comm_hook(None, fp16_compress_hook)
    backbone.train()
    backbone._set_static_graph()

    margin_loss = CombinedMarginLoss(
        64,
        args.margin_list[0], args.margin_list[1], args.margin_list[2],
        args.interclass_filtering_threshold)

    head = get_head(
        args.head,
        margin_loss=margin_loss, embedding_size=args.embedding_size,
        num_classes=args.num_classes, sample_rate=args.sample_rate, fp16=False)

    if args.use_lora:
        weights_path = os.path.join(args.load_pretrained, f"checkpoint_gpu_{rank}.pt")
        if os.path.isfile(weights_path):
            ckpt = torch.load(weights_path, weights_only=True)
            backbone.module.load_state_dict(ckpt["state_dict_backbone"], strict=False)
        else:
            ckpt = torch.load(os.path.join(args.load_pretrained, "model.pt"),
                              weights_only=True)
            backbone.module.load_state_dict(ckpt, strict=False)

        for p in head.parameters():
            p.requires_grad = True
        for p in backbone.parameters():
            p.requires_grad = False
        for name, p in backbone.named_parameters():
            if 'trainable_lora' in name:
                p.requires_grad = True

    total_params     = sum(p.numel() for p in backbone.parameters())
    trainable_params = (sum(p.numel() for p in backbone.parameters() if p.requires_grad)
                        + sum(p.numel() for p in head.parameters() if p.requires_grad))
    logging.info("Total Parameters    : %d", total_params)
    logging.info("Trainable Parameters: %d", trainable_params)

    head.train().cuda()
    if args.optimizer == "sgd":
        opt = torch.optim.SGD(
            params=[{"params": filter(lambda p: p.requires_grad, backbone.parameters())},
                    {"params": head.parameters()}],
            lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    elif args.optimizer == "adamw":
        opt = torch.optim.AdamW(
            params=[{"params": filter(lambda p: p.requires_grad, backbone.parameters())},
                    {"params": head.parameters()}],
            lr=args.lr, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")

    args.total_batch_size = args.batch_size * world_size
    args.warmup_step = args.num_image // args.total_batch_size * args.warmup_epoch
    args.total_step  = args.num_image // args.total_batch_size * args.num_epoch

    lr_scheduler = PolynomialLRWarmup(
        optimizer=opt, warmup_iters=args.warmup_step, total_iters=args.total_step)

    start_epoch = 0
    global_step = 0
    if args.resume:
        ckpt = torch.load(os.path.join(args.output, f"checkpoint_gpu_{rank}.pt"),
                          weights_only=True)
        start_epoch = ckpt["epoch"]
        global_step = ckpt["global_step"]
        backbone.module.load_state_dict(ckpt["state_dict_backbone"])
        head.load_state_dict(ckpt["state_dict_softmax_fc"])
        opt.load_state_dict(ckpt["state_optimizer"])
        lr_scheduler.load_state_dict(ckpt["state_lr_scheduler"])
        del ckpt

    for arg in vars(args):
        logging.info(": " + arg + " " * (25 - len(arg)) + str(getattr(args, arg)))

    callback_verification = CallBackVerification(
        val_targets=args.val_targets, rec_prefix=args.rec,
        summary_writer=summary_writer, wandb_logger=wandb_logger)
    callback_logging = CallBackLogging(
        frequent=args.frequent, total_step=args.total_step,
        batch_size=args.batch_size, start_step=global_step,
        writer=summary_writer)

    loss_am = AverageMeter()
    amp = torch.amp.GradScaler('cuda', growth_interval=100)

    for epoch in range(start_epoch, args.num_epoch):
        if isinstance(train_loader, DataLoader):
            train_loader.sampler.set_epoch(epoch)

        for _, (img, local_labels) in enumerate(train_loader):
            global_step += 1

            local_embeddings = backbone(img)
            loss: torch.Tensor = head(local_embeddings, local_labels)
            assert loss.requires_grad

            if args.fp16:
                amp.scale(loss).backward()
                if global_step % args.gradient_acc == 0:
                    amp.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(backbone.parameters(), 5)
                    amp.step(opt)
                    amp.update()
                    opt.zero_grad()
            else:
                loss.backward()
                if global_step % args.gradient_acc == 0:
                    torch.nn.utils.clip_grad_norm_(backbone.parameters(), 5)
                    opt.step()
                    opt.zero_grad()

            lr_scheduler.step()

            with torch.no_grad():
                if wandb_logger:
                    wandb_logger.log({
                        'Loss/Step Loss': loss.item(),
                        'Loss/Train Loss': loss_am.avg,
                        'Process/Step': global_step,
                        'Process/Epoch': epoch})
                loss_am.update(loss.item(), 1)
                callback_logging(global_step, loss_am, epoch, args.fp16,
                                 lr_scheduler.get_last_lr()[0], amp)
                if global_step % args.verbose == 0 and global_step > 0:
                    callback_verification(global_step, backbone)

        if args.save_all_states:
            torch.save({
                "epoch": epoch + 1,
                "global_step": global_step,
                "state_dict_backbone": backbone.module.state_dict(),
                "state_dict_softmax_fc": head.state_dict(),
                "state_optimizer": opt.state_dict(),
                "state_lr_scheduler": lr_scheduler.state_dict()
            }, os.path.join(args.output, f"checkpoint_gpu_{rank}.pt"))

        if rank == 0:
            path_module = os.path.join(args.output, "model.pt")
            torch.save(backbone.module.state_dict(), path_module)

        if args.dali:
            train_loader.reset()

    if rank == 0:
        torch.save(backbone.module.state_dict(),
                   os.path.join(args.output, "model.pt"))

    torch.distributed.barrier()
    destroy_process_group()


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    args = config.get_args()
    main(args)
