'''
@paper: GAN Prior Embedded Network for Blind Face Restoration in the Wild (CVPR2021)
@author: yangxy (yangtao9009@gmail.com)
'''
import os
import torch
import torch.backends.cudnn as cudnn
import numpy as np
from data import cfg_re50
from layers.functions.prior_box import PriorBox
from utils.nms.py_cpu_nms import py_cpu_nms
import cv2
from facemodels.retinaface import RetinaFace
from utils.box_utils import decode, decode_landm
import time


class RetinaFaceDetection(object):
    def __init__(self, base_dir, network='RetinaFace-R50'):
        torch.set_grad_enabled(False)
        cudnn.benchmark = True
        self.pretrained_path = os.path.join(base_dir, 'weights', network+'.pth')
        self.device = torch.cuda.current_device()
        self.cfg = cfg_re50
        self.net = RetinaFace(cfg=self.cfg, phase='test')
        self.load_model()
        self.net = self.net.cuda()

    def check_keys(self, pretrained_state_dict):
        ckpt_keys = set(pretrained_state_dict.keys())
        model_keys = set(self.net.state_dict().keys())
        used_pretrained_keys = model_keys & ckpt_keys
        unused_pretrained_keys = ckpt_keys - model_keys
        missing_keys = model_keys - ckpt_keys
        assert len(used_pretrained_keys) > 0, 'load NONE from pretrained checkpoint'
        return True

    def remove_prefix(self, state_dict, prefix):
        ''' Old style model is stored with all names of parameters sharing common prefix 'module.' '''
        f = lambda x: x.split(prefix, 1)[-1] if x.startswith(prefix) else x
        return {f(key): value for key, value in state_dict.items()}

    def load_model(self, load_to_cpu=False):
        if load_to_cpu:
            pretrained_dict = torch.load(self.pretrained_path, map_location=lambda storage, loc: storage)
        else:
            pretrained_dict = torch.load(self.pretrained_path, map_location=lambda storage, loc: storage.cuda())
        if "state_dict" in pretrained_dict.keys():
            pretrained_dict = self.remove_prefix(pretrained_dict['state_dict'], 'module.')
        else:
            pretrained_dict = self.remove_prefix(pretrained_dict, 'module.')
        self.check_keys(pretrained_dict)
        self.net.load_state_dict(pretrained_dict, strict=False)
        self.net.eval()
    
    def detect(self, img_raw, resize=1, confidence_threshold=0.7, nms_threshold=0.4, top_k=5000, keep_top_k=750, save_image=False):
        img = np.float32(img_raw)

        im_height, im_width = img.shape[:2]
        scale = torch.Tensor([img.shape[1], img.shape[0], img.shape[1], img.shape[0]])
        img -= (104, 117, 123)
        img = img.transpose(2, 0, 1)
        img = torch.from_numpy(img).unsqueeze(0)
        img = img.cuda()
        scale = scale.cuda()

        loc, conf, landms = self.net(img)  # forward pass

        priorbox = PriorBox(self.cfg, image_size=(im_height, im_width))
        priors = priorbox.forward()
        priors = priors.cuda()
        prior_data = priors.data
        boxes = decode(loc.data.squeeze(0), prior_data, self.cfg['variance'])
        boxes = boxes * scale / resize
        boxes = boxes.cpu().numpy()
        scores = conf.squeeze(0).data.cpu().numpy()[:, 1]
        landms = decode_landm(landms.data.squeeze(0), prior_data, self.cfg['variance'])
        scale1 = torch.Tensor([img.shape[3], img.shape[2], img.shape[3], img.shape[2],
                               img.shape[3], img.shape[2], img.shape[3], img.shape[2],
                               img.shape[3], img.shape[2]])
        scale1 = scale1.cuda()
        landms = landms * scale1 / resize
        landms = landms.cpu().numpy()

        # ignore low scores
        inds = np.where(scores > confidence_threshold)[0]
        boxes = boxes[inds]
        landms = landms[inds]
        scores = scores[inds]

        # keep top-K before NMS
        order = scores.argsort()[::-1][:top_k]
        boxes = boxes[order]
        landms = landms[order]
        scores = scores[order]

        # do NMS
        dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
        keep = py_cpu_nms(dets, nms_threshold)
        # keep = nms(dets, nms_threshold,force_cpu=args.cpu)
        dets = dets[keep, :]
        landms = landms[keep]

        # keep top-K faster NMS
        dets = dets[:keep_top_k, :]
        landms = landms[:keep_top_k, :]

        # sort faces(delete)
        '''
        fscores = [det[4] for det in dets]
        sorted_idx = sorted(range(len(fscores)), key=lambda k:fscores[k], reverse=False) # sort index
        tmp = [landms[idx] for idx in sorted_idx]
        landms = np.asarray(tmp)
        '''
        
        landms = landms.reshape((-1, 5, 2))
        landms = landms.transpose((0, 2, 1))
        landms = landms.reshape(-1, 10, )
        return dets, landms
    
    def detect_batch(self, img_raw, resize=1, confidence_threshold=0.7, nms_threshold=0.4, top_k=5000, keep_top_k=750, save_image=False):
            # The input img_raw is now a PyTorch tensor batch (B, C, H, W) from the DataLoader
            
            # 1. Move to CPU and convert to NumPy for image size calculation (only for the first image)
            # We assume all images in the batch are the same size.
            img_np = img_raw[0].cpu().numpy() # Take the first image (C, H, W)
            
            # Original code expects HWC, so we transpose for size
            im_height, im_width = img_np.shape[1], img_np.shape[2]
            
            # Scale tensor creation remains largely the same, but based on H, W
            scale = torch.Tensor([im_width, im_height, im_width, im_height])

            # --- TENSOR NORMALIZATION START ---
            
            # 2. Reshape the mean values (104, 117, 123) to be subtracted along the Channel dimension (C=3)
            mean_bgr = torch.tensor([104.0, 117.0, 123.0]).cuda() # Use Float tensor
            # Reshape to (1, 3, 1, 1) to enable broadcasting across the batch and HxW dimensions
            mean_bgr = mean_bgr.view(1, 3, 1, 1)
            
            # img_raw is already a tensor in the original code flow (passed from the main script)
            # We need to ensure it's on the device and is float
            img = img_raw.float().cuda()
            
            # Perform the subtraction. Subtraction is now broadcastable: (B, C, H, W) - (1, C, 1, 1)
            # NOTE: The input tensor from torchvision is RGB, but the mean is BGR. 
            # Since F.to_tensor was used, the channels are C, H, W. Assuming the model expects BGR.
            # If input is RGB (R:0, G:1, B:2) and mean is BGR (B:104, G:117, R:123), a channel swap might be needed.
            # Based on the original code's NumPy usage: `img -= (104, 117, 123)` on HWC BGR.
            # Assuming your input tensor is BGR (B:0, G:1, R:2) or the model handles the order.
            # Since the original code was:
            # img = np.float32(img_raw.cpu()) # HWC (assumed)
            # img -= (104, 117, 123) # BGR mean subtraction
            
            # If your tensor input is (B, C, H, W), and you want to subtract BGR mean:
            # We must subtract B from B, G from G, R from R.
            # If your channel order is RGB (0:R, 1:G, 2:B)
            # BGR means: (104, 117, 123)
            # Correct means for RGB input: (123, 117, 104) -> (R, G, B)
            mean_rgb = torch.tensor([123.0, 117.0, 104.0]).cuda().view(1, 3, 1, 1) 
            
            # Subtraction. The input tensor is already C, H, W and on GPU.
            img = img * 255.0 # Denormalize back to 0-255 range
            img -= mean_rgb
            
            # --- TENSOR NORMALIZATION END ---
            
            # 3. Transpose and Unsqueeze are no longer needed, as the tensor is already (B, C, H, W)
            # The following lines from the original code are commented/removed:
            # img -= (104, 117, 123) # (The problematic line)
            # img = img.transpose(2, 0, 1) # No need to transpose
            # img = torch.from_numpy(img).unsqueeze(0) # No need to convert or unsqueeze
            
            # 4. Move scales to GPU
            scale = scale.cuda()

            # Scale tensor needs to be expanded for the batch if used directly in calculations outside the loop, 
            # but the way it's used in decode() below, we can stick to the original logic for now.

            loc, conf, landms = self.net(img)  # forward pass
            
            # The rest of the code that uses 'img.shape' must be adapted for the batch:
            # Instead of img.shape[2] and img.shape[3], we use the pre-calculated sizes
            
            priorbox = PriorBox(self.cfg, image_size=(im_height, im_width))
            priors = priorbox.forward()
            priors = priors.cuda()
            prior_data = priors.data
            
            # Decode functions operate on the first dimension (which is batch size)
            # We need to process each item in the batch and return a list of detections/landmarks
            
            # To match the main script's expected output:
            # batch_facebs, batch_landms = facedetector.module.detect(images)
            # which implies a return of two lists/tuples of numpy arrays, one per image in the batch.
            
            batch_boxes = []
            batch_landms = []
            
            for i in range(loc.size(0)):
                # Decode boxes and scores for the current image in the batch
                boxes = decode(loc.data[i].squeeze(0), prior_data, self.cfg['variance'])
                scores = conf[i].squeeze(0).data.cpu().numpy()[:, 1]
                landm_i = decode_landm(landms.data[i].squeeze(0), prior_data, self.cfg['variance'])

                # Adjust scales based on original image size
                scale = torch.Tensor([im_width, im_height, im_width, im_height]).cuda()
                boxes = boxes * scale / resize
                boxes = boxes.cpu().numpy()

                scale1 = torch.Tensor([im_width, im_height, im_width, im_height,
                                    im_width, im_height, im_width, im_height,
                                    im_width, im_height]).cuda()
                landm_i = landm_i * scale1 / resize
                landm_i = landm_i.cpu().numpy()

                # The rest of the NMS and post-processing logic (per image)
                
                # ignore low scores
                inds = np.where(scores > confidence_threshold)[0]
                boxes_i = boxes[inds]
                landm_i = landm_i[inds]
                scores_i = scores[inds]

                # keep top-K before NMS
                order = scores_i.argsort()[::-1][:top_k]
                boxes_i = boxes_i[order]
                landm_i = landm_i[order]
                scores_i = scores_i[order]

                # do NMS
                dets = np.hstack((boxes_i, scores_i[:, np.newaxis])).astype(np.float32, copy=False)
                keep = py_cpu_nms(dets, nms_threshold)
                dets = dets[keep, :]
                landm_i = landm_i[keep]

                # keep top-K faster NMS
                dets = dets[:keep_top_k, :]
                landm_i = landm_i[:keep_top_k, :]
                
                # Final reshape and append
                landm_i = landm_i.reshape((-1, 5, 2))
                landm_i = landm_i.transpose((0, 2, 1))
                landm_i = landm_i.reshape(-1, 10, )
                
                batch_boxes.append(dets)
                batch_landms.append(landm_i)

            return batch_boxes, batch_landms
