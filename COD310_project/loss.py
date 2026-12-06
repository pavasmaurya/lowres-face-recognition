import csv
import functools
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import klal_paths as paths                                                # noqa: E402

sys.path.insert(0, paths.OWNER_FT)
sys.path.insert(0, os.path.join(paths.PROJECT_DIR, "grounding", "pydeps_cv2"))
import cv2                                                                # noqa: E402
import numpy as np                                                        # noqa: E402
import torch                                                              # noqa: E402
import torch.distributed as dist                                          # noqa: E402

import train_custom                                                       # noqa: E402  (patches the 6d loss on import)
from llamafactory.data import collator as lf_collator                     # noqa: E402

HP = {name: float(os.environ.get(name, default)) for name, default in (
    ("KLAL_LAMBDA_F", 1.0), ("KLAL_LAMBDA_P", 1.0), ("KLAL_FACE_TARGET", 0.95), ("KLAL_PARTS_MIX", 0.7),
    ("KLAL_RAMP_STEPS", 126), ("KLAL_SINK_FACTOR", 5.0))}
SUPERVISED_LAYERS = tuple(range(4, 36))
TRAIN_ATTENTION = HP["KLAL_LAMBDA_F"] > 0 or HP["KLAL_LAMBDA_P"] > 0
PATCH, TOKEN = 16, 32
CHECK_FIRST_STEP = True

Trainer = train_custom.Trainer
six_d_compute_loss = Trainer.compute_loss          # the owner's patched loss (train_custom.compute_loss)


def is_main_process():
    """Rank 0 (prints only there)."""
    return int(os.environ.get("LOCAL_RANK", "0")) == 0


# ------------------------------------------------------------------ targets
@functools.lru_cache(maxsize=1)
def target_index():
    """normalised image path -> its target file ('' = no target), from build_targets.py's index."""
    with open(os.path.join(paths.TARGETS_DIR, "index.csv")) as index_file:
        return {os.path.normpath(r["image"]): r["target"] for r in csv.DictReader(index_file)}


def index_key(path):
    """An image path as the collator gives it -> the key of the target index: v3 images are indexed relative to the v3
    media dir (as the sample files name them), the re-crops by their absolute path."""
    key = os.path.normpath(path)
    if key in target_index() or not os.path.isabs(key):
        return key
    return os.path.normpath(os.path.relpath(key, paths.V3_MEDIA_DIR))


def token_fractions(mask):
    """Share of each 32 x 32 token cell inside a frame-sized float mask, flattened in raster order."""
    height, width = mask.shape
    return mask.reshape(height // TOKEN, TOKEN, width // TOKEN, TOKEN).mean(axis=(1, 3)).ravel()


KNOWN_MIN = 0.5            # a re-crop token with less than half of its cell inside the v3 crop has no mask: left out


@functools.lru_cache(maxsize=4096)
def token_targets(path, grid_h, grid_w):
    """(f, p, known) token coverage of one image in the frame the model sees, or None if the image has no target.
    known = False for re-crop tokens mostly outside the v3 crop (no mask there, build_targets.py); True elsewhere."""
    target = target_index().get(index_key(path), "")
    if not target:
        return None
    frame_w, frame_h = grid_w * PATCH, grid_h * PATCH
    with np.load(target) as stored:
        masks = [stored["face"].astype(np.float32), stored["parts"].astype(np.float32)]
        masks.append(stored["known"].astype(np.float32) if "known" in stored.files else np.ones_like(masks[0]))
    if masks[0].shape != (frame_h, frame_w):                 # the processor resized the image to this frame
        masks = [cv2.resize(m, (frame_w, frame_h), interpolation=cv2.INTER_AREA) for m in masks]
    return token_fractions(masks[0]), token_fractions(masks[1]), token_fractions(masks[2]) >= KNOWN_MIN


# ------------------------------------------------------------------ collator: keep the image paths (as GR5)
_original_collate = lf_collator.MultiModalDataCollatorForSeq2Seq.__call__


def collate_keeping_paths(self, features):
    """The collator, plus batch["klal_image_paths"] = each sample's image paths (the collator drops them)."""
    paths_per_sample = [list(feature.get("images") or []) for feature in features]
    batch = _original_collate(self, features)
    batch["klal_image_paths"] = paths_per_sample
    return batch


lf_collator.MultiModalDataCollatorForSeq2Seq.__call__ = collate_keeping_paths


# ------------------------------------------------------------------ row capture (GR5's, layers 4-35, plus the check)
class RowCapture:
    """Answer-row attention of the supervised layers, for every sample of the batch."""

    def __init__(self):
        self.rows = None            # (B,) answer row of each sample, or None = capture nothing
        self.captured = {}          # layer -> (B, heads, keys) attention weights
        self.check = False          # compare the recomputed row with sdpa's output once (first step)
        self.check_result = {}


CAPTURE = RowCapture()


def capturing_sdpa(module, query, key, value, attention_mask, **kwargs):
    """The library's sdpa; in the supervised layers also softmax(q . K^T * scale + causal mask) of each sample's row."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward, repeat_kv
    output = sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
    if CAPTURE.rows is not None and module.layer_idx in SUPERVISED_LAYERS:
        batch = torch.arange(query.shape[0], device=query.device)
        rows = CAPTURE.rows.to(query.device)
        q = query[batch, :, rows]                                                   # (B, heads, dim)
        keys = repeat_kv(key, module.num_key_value_groups)                          # (B, heads, keys, dim)
        scores = torch.einsum("bhd,bhkd->bhk", q.float(), keys.float()) * module.scaling
        positions = torch.arange(keys.shape[2], device=query.device)
        blocked = positions[None, :] > rows[:, None]                                # causal
        if attention_mask is not None:                                              # padding, if the model passes a mask
            row_mask = attention_mask[batch, 0, rows] if attention_mask.shape[2] > 1 else attention_mask[batch, 0, 0]
            if row_mask.dtype == torch.bool:
                blocked = blocked | ~row_mask
            else:
                scores = scores + row_mask[:, None, :].float()
        scores = scores.masked_fill(blocked[:, None, :], float("-inf"))
        probabilities = torch.softmax(scores, dim=-1)
        CAPTURE.captured[module.layer_idx] = probabilities
        if CAPTURE.check and module.layer_idx not in CAPTURE.check_result:
            # no_grad: the check runs only in the first forward, not in the checkpoint's recompute, so it must save
            # nothing for backward (else non-reentrant checkpointing sees a different number of saved tensors)
            with torch.no_grad():
                values = repeat_kv(value, module.num_key_value_groups).float()      # (B, heads, keys, dim)
                mine = torch.einsum("bhk,bhkd->bhd", probabilities, values)
                theirs = output[0][batch, rows].float()                             # sdpa output: (B, seq, heads, dim)
                CAPTURE.check_result[module.layer_idx] = float((mine - theirs).norm() / theirs.norm().clamp(min=1e-12))
    return output


def register_capturing_attention(model):
    """Route the LLM's attention through capturing_sdpa (same causal mask as sdpa); the vision tower keeps sdpa."""
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    AttentionInterface.register("klal_capture", capturing_sdpa)
    AttentionMaskInterface.register("klal_capture", sdpa_mask)
    inner = model.module if hasattr(model, "module") else model
    inner.config.text_config._attn_implementation = "klal_capture"


def answer_rows(labels):
    """Each sample's position whose logits predict its first answer token (first supervised label - 1)."""
    supervised = labels != -100
    return supervised.float().argmax(dim=1) - 1


# ------------------------------------------------------------------ the attention terms
def image_token_spans(inputs, image_paths, image_token_id):
    """Per sample: [(path, token positions, grid_h, grid_w)] of its images, in prompt order."""
    grids = inputs["image_grid_thw"].tolist()
    spans, image_index = [], 0
    for b, sample_paths in enumerate(image_paths):
        positions = (inputs["input_ids"][b] == image_token_id).nonzero().flatten()
        start, sample_spans = 0, []
        for path in sample_paths:
            _, grid_h, grid_w = grids[image_index]
            image_index += 1
            n = (grid_h // 2) * (grid_w // 2)
            sample_spans.append((path, positions[start:start + n], grid_h, grid_w))
            start += n
        spans.append((positions, sample_spans))
    return spans


def image_terms(attention_all, image_positions, token_positions, f, p, known):
    """(hinge, KL, face mass, face share / area, union enrichment) of one image in one layer (module docstring)."""
    attention = attention_all[token_positions]
    keep = attention <= HP["KLAL_SINK_FACTOR"] * attention_all[image_positions].mean()       # sink tokens out
    keep = keep & known                                                                       # no mask there
    a = attention * keep
    a = a / a.sum().clamp(min=1e-12)
    f, p = f * keep, p * keep
    face_mass = (a * f).sum()
    hinge = torch.clamp(HP["KLAL_FACE_TARGET"] - face_mass, min=0)
    inside = a * f / face_mass.clamp(min=1e-12)
    target = (1 - HP["KLAL_PARTS_MIX"]) * f / f.sum().clamp(min=1e-12)
    if p.sum() > 0:
        target = target + HP["KLAL_PARTS_MIX"] * p / p.sum()
    target = target / target.sum().clamp(min=1e-12)
    support = target > 0
    kl = (target[support] * (target[support].log() - inside[support].clamp(min=1e-12).log())).sum()
    share_over_area = face_mass / (f.sum() / keep.sum().clamp(min=1)).clamp(min=1e-12)
    parts_share = (a * p).sum() / face_mass.clamp(min=1e-12)
    enrichment = parts_share / (p.sum() / f.sum().clamp(min=1e-12)).clamp(min=1e-12) if p.sum() > 0 else None
    return hinge, kl, face_mass, share_over_area, enrichment


def attention_terms(inputs, image_paths, image_token_id):
    """Per sample: (mean hinge, mean KL) over (layers, images with a target), plus metric sums for the log."""
    hinges, kls, metrics = [], [], {"n": 0, "face_mass": 0.0, "share_over_area": 0.0, "enrichment": 0.0, "n_enr": 0}
    device = inputs["input_ids"].device
    for b, (positions, sample_spans) in enumerate(image_token_spans(inputs, image_paths, image_token_id)):
        sample_hinges, sample_kls = [], []
        for path, token_positions, grid_h, grid_w in sample_spans:
            targets = token_targets(path, grid_h, grid_w)
            if targets is None:
                continue
            f = torch.tensor(targets[0], device=device, dtype=torch.float32)
            p = torch.tensor(targets[1], device=device, dtype=torch.float32)
            known = torch.tensor(targets[2], device=device)
            for layer in SUPERVISED_LAYERS:
                attention_all = CAPTURE.captured[layer][b].mean(dim=0)                  # head average
                hinge, kl, mass, ratio, enrichment = image_terms(attention_all, positions, token_positions, f, p, known)
                sample_hinges.append(hinge)
                sample_kls.append(kl)
                metrics["n"] += 1
                metrics["face_mass"] += float(mass)
                metrics["share_over_area"] += float(ratio)
                if enrichment is not None:
                    metrics["enrichment"] += float(enrichment)
                    metrics["n_enr"] += 1
        zero = torch.zeros((), device=device)
        hinges.append(torch.stack(sample_hinges).mean() if sample_hinges else zero)
        kls.append(torch.stack(sample_kls).mean() if sample_kls else zero)
    return torch.stack(hinges), torch.stack(kls), metrics


def normalised(self, per_sample, num_items_in_batch):
    """Per-sample values summed and scaled exactly as train_custom.compute_loss scales the 6d loss (as GR5)."""
    if num_items_in_batch is None:
        return per_sample.mean()
    loss = per_sample.sum() / num_items_in_batch.to(per_sample.device)
    if self.args.average_tokens_across_devices and (self.model_accepts_loss_kwargs or self.compute_loss_func):
        loss = loss * (self.accelerator.num_processes if self.args.n_gpu <= 1 else self.args.n_gpu)
    return loss


def parts_weight(step):
    """LAMBDA_P(t): rises linearly from 0 to LAMBDA_P over the first RAMP_STEPS optimiser steps (face first, then parts)."""
    return HP["KLAL_LAMBDA_P"] * min(1.0, step / HP["KLAL_RAMP_STEPS"])


# ------------------------------------------------------------------ validation metrics
EVAL_SUMS = {"n": 0, "face_mass": 0.0, "share_over_area": 0.0, "enrichment": 0.0, "n_enr": 0}


def add_eval_metrics(metrics):
    """Accumulate one evaluation batch's metric sums."""
    for name in EVAL_SUMS:
        EVAL_SUMS[name] += metrics[name]


def report_eval_metrics(step):
    """Sum the validation metrics over all processes and print their means (rank 0)."""
    sums = torch.tensor([EVAL_SUMS[k] for k in EVAL_SUMS], dtype=torch.float64, device="cuda")
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(sums)
    n, face_mass, ratio, enrichment, n_enr = sums.tolist()
    if is_main_process() and n > 0:
        print(f"[train_klal] VAL step {step} attention layers 4-35, answer row, all validation images with a target: "
              f"face mass {face_mass / n:.4f} | face share / area {ratio / n:.4f} | union part enrichment "
              f"{enrichment / max(n_enr, 1):.4f} | (image, layer) pairs {int(n)}", flush=True)
    for name in EVAL_SUMS:
        EVAL_SUMS[name] = 0 if name in ("n", "n_enr") else 0.0


_original_evaluate = Trainer.evaluate


def evaluate_with_metrics(self, *args, **kwargs):
    """The Trainer's evaluation, then the attention metrics gathered during it."""
    result = _original_evaluate(self, *args, **kwargs)
    report_eval_metrics(self.state.global_step)
    return result


Trainer.evaluate = evaluate_with_metrics


# ------------------------------------------------------------------ the wrapped loss
def first_step_checks(extra, layer, n_pairs):
    """The recompute check (relative difference to sdpa's output) and the gradient of the terms w.r.t. the rows."""
    worst = max(CAPTURE.check_result.values()) if CAPTURE.check_result else float("nan")
    gradient = torch.autograd.grad(extra.sum(), CAPTURE.captured[layer], retain_graph=True, allow_unused=True)[0]
    norm = float(gradient.norm()) if gradient is not None else 0.0
    if is_main_process():
        print(f"[train_klal] CHECK recompute vs sdpa: max relative difference over layers {worst:.3e} "
              f"({len(CAPTURE.check_result)} layers)", flush=True)
        print(f"[train_klal] CHECK gradient of the attention terms w.r.t. layer {layer}'s rows: norm {norm:.3e}", flush=True)
    assert norm > 0 or n_pairs == 0, "KLAL: the attention terms have no gradient (check use_reentrant_gc: false)"
    assert worst < 1e-2, f"KLAL: the recomputed row differs from sdpa's output by {worst:.3e}"


def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
    """6d loss + the attention terms while training; plain 6d (plus captured metrics) in evaluation."""
    global CHECK_FIRST_STEP
    image_paths = inputs.pop("klal_image_paths")
    image_token_id = self.data_collator.processor.image_token_id
    if not model.training:
        CAPTURE.rows, CAPTURE.captured = answer_rows(inputs["labels"]), {}
        result = six_d_compute_loss(self, model, inputs, return_outputs=return_outputs,
                                    num_items_in_batch=num_items_in_batch, **kwargs)
        with torch.no_grad():
            add_eval_metrics(attention_terms(inputs, image_paths, image_token_id)[2])
        CAPTURE.rows = None
        return result
    if not TRAIN_ATTENTION:                                    # the matched baseline: the 6d loss only
        CAPTURE.rows = None
        return six_d_compute_loss(self, model, inputs, return_outputs=return_outputs,
                                  num_items_in_batch=num_items_in_batch, **kwargs)
    CAPTURE.rows, CAPTURE.captured, CAPTURE.check = answer_rows(inputs["labels"]), {}, CHECK_FIRST_STEP
    # CAPTURE.rows stays set: non-reentrant checkpointing reruns the forward during backward, and the rerun must capture
    # the same rows, or it saves a different number of tensors (CheckpointError, GR5 smoke 2026-10-16).
    loss, outputs = six_d_compute_loss(self, model, dict(inputs), return_outputs=True, num_items_in_batch=num_items_in_batch)
    layer = SUPERVISED_LAYERS[0]
    assert len(CAPTURE.captured) == len(SUPERVISED_LAYERS) and CAPTURE.captured[layer].requires_grad, \
        "KLAL: the captured attention rows have no gradient (set use_reentrant_gc: false)"
    hinge, kl, metrics = attention_terms(inputs, image_paths, image_token_id)
    weight_p = parts_weight(self.state.global_step)
    extra = HP["KLAL_LAMBDA_F"] * hinge + weight_p * kl
    if CHECK_FIRST_STEP:
        first_step_checks(extra, layer, metrics["n"])
    CAPTURE.check = False
    extra_loss = normalised(self, extra, num_items_in_batch)
    if (CHECK_FIRST_STEP or self.state.global_step % self.args.logging_steps == 0) and is_main_process():
        n = max(metrics["n"], 1)
        print(f"[train_klal] step {self.state.global_step} L_6d {float(loss):.4f} L_F {float(hinge.mean()):.4f} "
              f"L_P {float(kl.mean()):.4f} lambda_P {weight_p:.3f} extra {float(extra_loss):.4f} | train face share/area "
              f"{metrics['share_over_area'] / n:.4f} union enrichment {metrics['enrichment'] / max(metrics['n_enr'], 1):.4f}",
              flush=True)
    CHECK_FIRST_STEP = False
    loss = loss + extra_loss
    return (loss, outputs) if return_outputs else loss


Trainer.compute_loss = compute_loss

if __name__ == "__main__":
    if is_main_process():
        print(f"[train_klal] {HP} layers={SUPERVISED_LAYERS[0]}-{SUPERVISED_LAYERS[-1]} train_attention={TRAIN_ATTENTION} "
              f"6d: LOSS_MODE={train_custom.MODE} {train_custom.HP} (train_custom.py imported, its loss patched in)", flush=True)
    from llamafactory.model import loader as lf_loader
    _original_load_model = lf_loader.load_model

    def load_model_with_capture(*args, **kwargs):
        """LLaMA-Factory's load_model, then the LLM's attention routed through capturing_sdpa."""
        model = _original_load_model(*args, **kwargs)
        register_capturing_attention(model)
        return model
    lf_loader.load_model = load_model_with_capture
    import llamafactory.train.sft.workflow as sft_workflow
    sft_workflow.load_model = load_model_with_capture
    from llamafactory.train.tuner import run_exp
    run_exp()
