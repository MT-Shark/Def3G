#!/usr/bin/env python3
"""
render_eval.py

Combines rendering and metric computation derived from render_compute_metrics.py.
Provides CLI flags to enable/disable metrics and to save rendered images with a configurable fid threshold.

Usage examples:
  python render_eval.py --iteration 1000                # compute metrics (default)
  python render_eval.py --iteration 1000 --no_metrics  # only render (no metrics) when rendering functions used
  python render_eval.py --iteration 1000 --save_images --save_fid_threshold 0.5

This file is intentionally conservative: it implements the core one-split routine and the overall
wrapper for train/val/test and does not modify other files.
"""

import os
import json
import torch
import torch.nn.functional as F
import einops
import numpy as np
from tqdm import tqdm
import imageio
import torchvision

from argparse import ArgumentParser
from scene import Scene, DeformModel, GaussianModel
from gaussian_renderer import render
from arguments import ModelParams, PipelineParams, get_combined_args
from utils.loss_utils import ssim, create_window
from utils.image_utils import psnr
import lpips

from evaluator import MetricsEvaluatorConfig, MetricsEvaluator


# Evaluator default config (same as original)
config = MetricsEvaluatorConfig(
    device=torch.device("cuda"),
    enable_semantics=False,
    enable_imaging=False,
    enable_basic_metrics=False,
    enable_fourier=True,
)
evaluator = MetricsEvaluator(config)


def compute_motion_mask(gaussians, deform, static_threshold=0.01, steps=75, dt=0.01):
    """Compute static/motion mask for points in gaussians using deform.step."""
    xyz = gaussians.get_xyz
    deform_code = gaussians.get_deform_code
    # baseline displacement at t=0
    dxyz0, _, _ = deform.step(xyz, torch.zeros((len(deform_code), 1), device='cuda'), deform_code)
    sampled_time = torch.arange(0, steps, device='cuda') / 100.0
    sampled_time = einops.repeat(sampled_time, 't -> n_points t', n_points=xyz.shape[0])
    static_mask = torch.ones_like(sampled_time[:, 0], dtype=torch.bool)
    for i in range(steps):
        dxyz_t, _, _ = deform.step(xyz, sampled_time[:, i:i+1], deform_code, dt)
        static_mask &= ((dxyz_t - dxyz0).norm(dim=1) < static_threshold)
    motion_mask = ~static_mask
    return static_mask, motion_mask


def _to_batch(tensor):
    if tensor is None:
        return None
    if tensor.dim() == 3:
        return tensor.unsqueeze(0)
    return tensor


def _mask_to_batch(mask, ref_tensor):
    """Normalize mask to shape (B,1,H,W) where ref_tensor has shape (B,C,H,W) or (C,H,W)."""
    if mask is None:
        return None
    if ref_tensor is None:
        if mask.dim() == 4:
            return mask
        if mask.dim() == 3:
            return mask.mean(dim=0, keepdim=True).unsqueeze(0)
        if mask.dim() == 2:
            return mask.unsqueeze(0).unsqueeze(0)
    ref = _to_batch(ref_tensor)
    B = ref.shape[0]
    if mask.dim() == 4:
        return mask
    if mask.dim() == 3:
        m = mask.mean(dim=0, keepdim=True)
        return m.unsqueeze(0).expand(B, -1, -1, -1)
    if mask.dim() == 2:
        return mask.unsqueeze(0).unsqueeze(0).expand(B, -1, -1, -1)
    if mask.dim() == 1:
        return mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).expand(B, -1, -1, -1)


def filter_mask(seg, threshold=0.0):
    """Convert a segmentation tensor to a 2D boolean mask using a threshold.
    seg: Tensor of shape (H,W) or (C,H,W) or similar. Returns a boolean Tensor (H,W).
    """
    if seg is None:
        return None
    # convert to float for thresholding
    try:
        segf = seg.float()
    except Exception:
        segf = seg

    # if multi-channel, consider pixel foreground if any channel exceeds threshold
    if segf.dim() == 3:
        mask = (segf > threshold).any(dim=0)
    elif segf.dim() == 2:
        mask = (segf > threshold)
    else:
        # fallback: reduce to 2D
        mask = (segf.mean(dim=0) > threshold)

    # 将值==255的像素强制设为0
    mask = mask & (segf != 255)

    return mask


def masked_psnr(pred, gt, mask):
    """Compute PSNR only over pixels where mask>0. Mask may be (C,H,W), (1,H,W) or (H,W).
    pred,gt can be (C,H,W) or (B,C,H,W).
    Returns scalar float (per-batch mean if batch>1).
    Implementation matches original: 20 * log10(1.0 / sqrt(mse))
    """
    pred_b = _to_batch(pred)
    gt_b = _to_batch(gt)
    mask_b = _mask_to_batch(mask, pred_b)

    # Compute per-pixel squared error, then average over channels: (B,H,W)
    per_pixel_mse = ((pred_b - gt_b) ** 2).mean(dim=1)  # average over channels
    mask_spatial = (mask_b[:, 0] > 0).float()  # (B,H,W)
    denom = mask_spatial.sum(dim=(1, 2)).clamp(min=1.0)
    # Average MSE over masked pixels for each batch element: (B, 1)
    masked_mse = (per_pixel_mse * mask_spatial).sum(dim=(1, 2), keepdim=True) / denom.unsqueeze(1)
    # Original formula: 20 * log10(1.0 / sqrt(mse))
    psnr_vals = 20.0 * torch.log10(1.0 / torch.sqrt(masked_mse))
    if psnr_vals.numel() == 1:
        return float(psnr_vals.item())
    return [float(v) for v in psnr_vals.squeeze()]


def masked_ssim(pred, gt, mask, window_size=11):
    """Compute SSIM averaged only over masked pixels.
    Uses same internal window as utils.loss_utils._ssim but averages masked spatial locations.
    Returns scalar float (per-batch mean if batch>1).
    """
    pred_b = _to_batch(pred)
    gt_b = _to_batch(gt)
    mask_b = _mask_to_batch(mask, pred_b)

    B, C, H, W = pred_b.shape
    window = create_window(window_size, C)
    if pred_b.is_cuda:
        window = window.cuda(pred_b.get_device())
    window = window.type_as(pred_b)

    mu1 = F.conv2d(pred_b, window, padding=window_size // 2, groups=C)
    mu2 = F.conv2d(gt_b, window, padding=window_size // 2, groups=C)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred_b * pred_b, window, padding=window_size // 2, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(gt_b * gt_b, window, padding=window_size // 2, groups=C) - mu2_sq
    sigma12 = F.conv2d(pred_b * gt_b, window, padding=window_size // 2, groups=C) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    ssim_spatial = ssim_map.mean(dim=1)

    mask_spatial = (mask_b[:, 0] > 0).float()
    denom = mask_spatial.sum(dim=(1, 2)).clamp(min=1.0)
    masked_ssim_vals = (ssim_spatial * mask_spatial).sum(dim=(1, 2)) / denom

    if masked_ssim_vals.numel() == 1:
        return float(masked_ssim_vals.item())
    return [float(v) for v in masked_ssim_vals]


def masked_lpips(lpips_fn, pred, gt, mask):
    """Compute LPIPS by directly applying mask to both images.
    pred,gt: (C,H,W) or (1,C,H,W)
    mask: (C,H,W) or (1,H,W) or (H,W)
    Returns float.
    """
    pred_b = _to_batch(pred)
    gt_b = _to_batch(gt)
    mask_b = _mask_to_batch(mask, pred_b)

    # ensure batch size handling: LPIPS can accept batch >1 but we keep behavior simple
    if mask_b is None:
        # fallback to whole-image LPIPS
        try:
            device = next(lpips_fn.parameters()).device
        except Exception:
            device = pred_b.device
        try:
            val = lpips_fn(pred_b.to(device), gt_b.to(device))
            return float(val.item())
        except Exception:
            return 0.0

    # apply mask to both images (broadcast over channels)
    # mask_b shape: (B,1,H,W), pred_b/gt_b: (B,C,H,W)
    mask_b = mask_b.type_as(pred_b)
    pred_masked = pred_b * mask_b
    gt_masked = gt_b * mask_b

    try:
        device = next(lpips_fn.parameters()).device
    except Exception:
        device = pred_b.device

    try:
        val = lpips_fn(pred_masked.to(device), gt_masked.to(device))
        return float(val.item())
    except Exception:
        # fallback to whole-image LPIPS
        try:
            val = lpips_fn(pred_b.to(device), gt_b.to(device))
            return float(val.item())
        except Exception:
            return 0.0


def render_compute_metrics_oneSplit(model_path, load2gpu_on_the_fly, is_6dof, name, iteration, views,
                                    gaussians, pipeline, background, deform,
                                    args, static_threshold=0.01, dt=0.01, extrapolate=False):
    """Render a split (train/val/test). If args.no_metrics is False, compute PSNR/SSIM/LPIPS.
    If args.save_images is True and fid > args.save_fid_threshold, save masked render + gt.
    Returns metric dicts (psnr_dict, ssim_dict, lpips_dict) and optionally Fourier dicts when extrapolate.
    """
    # Determine output folder structure - always create all three folders
    use_seg_mask = getattr(args, 'seg_mask', False)
    
    # Create folders for all three settings
    render_path_full = os.path.join(model_path, name, f"ours_{iteration}", "output", "full", "renders")
    gts_path_full = os.path.join(model_path, name, f"ours_{iteration}", "output", "full", "gt")
    os.makedirs(render_path_full, exist_ok=True)
    os.makedirs(gts_path_full, exist_ok=True)
    
    if use_seg_mask:
        render_path_fg = os.path.join(model_path, name, f"ours_{iteration}", "output", "foreground", "renders")
        gts_path_fg = os.path.join(model_path, name, f"ours_{iteration}", "output", "foreground", "gt")
        render_path_bg = os.path.join(model_path, name, f"ours_{iteration}", "output", "background", "renders")
        gts_path_bg = os.path.join(model_path, name, f"ours_{iteration}", "output", "background", "gt")
        os.makedirs(render_path_fg, exist_ok=True)
        os.makedirs(gts_path_fg, exist_ok=True)
        os.makedirs(render_path_bg, exist_ok=True)
        os.makedirs(gts_path_bg, exist_ok=True)

    lpips_fn = lpips.LPIPS(net='alex').to('cuda')

    # compute motion/static masks
    with torch.no_grad():
        static_mask, motion_mask = compute_motion_mask(gaussians, deform, static_threshold, steps=75, dt=dt)

    # prepare base deformations arrays
    xyz = gaussians.get_xyz
    deform_code = gaussians.get_deform_code
    d_xyz = torch.zeros_like(gaussians.get_xyz)
    d_rotation = torch.zeros_like(gaussians.get_rotation)
    d_scaling = torch.zeros_like(gaussians.get_scaling)
    t0 = torch.zeros_like(xyz[..., :1])

    # set static points deformation at t=0
    if static_mask.any():
        d_xyz[static_mask], d_rotation[static_mask], d_scaling[static_mask] = deform.step(
            xyz[static_mask], t0[static_mask], deform_code[static_mask]
        )

    from collections import defaultdict
    # Full image metrics (no mask)
    psnr_dict_full = defaultdict(list)
    ssim_dict_full = defaultdict(list)
    lpips_dict_full = defaultdict(list)
    
    # Foreground metrics when seg_mask is used
    psnr_dict_fg = defaultdict(list)
    ssim_dict_fg = defaultdict(list)
    lpips_dict_fg = defaultdict(list)
    
    # Background metrics when seg_mask is used
    psnr_dict_bg = defaultdict(list)
    ssim_dict_bg = defaultdict(list)
    lpips_dict_bg = defaultdict(list)

    pred_dict = defaultdict(list)
    gt_dict = defaultdict(list)

    with torch.no_grad():
        for idx, view in enumerate(tqdm(views, desc=f"Rendering {name}")):
            if load2gpu_on_the_fly:
                view.load2device()

            fid = view.fid
            time_input = fid.unsqueeze(0).expand(xyz.shape[0], -1)
            if motion_mask.any():
                d_xyz[motion_mask], d_rotation[motion_mask], d_scaling[motion_mask] = deform.step(
                    xyz[motion_mask], time_input[motion_mask], deform_code[motion_mask], dt
                )

            results = render(view, gaussians, pipeline, background, d_xyz, d_rotation, d_scaling, is_6dof)
            rendering = results['render']

            mask = torch.ones_like(rendering, dtype=torch.float32)
            # depth/seg masking if available on args
            if getattr(args, 'max_depth', 0) > 0:
                depth = view.depth
                depth_mask = (depth < args.max_depth).float().unsqueeze(0)
                mask = mask * depth_mask
            elif getattr(args, 'seg_mask', False):
                seg = view.seg
                seg_mask = filter_mask(seg, getattr(args, 'seg_mask_threshold', 0.0))
                if seg_mask is not None:
                    seg_mask = seg_mask.unsqueeze(0)
                    mask = mask * seg_mask

            gt_image = view.original_image
            render_masked = rendering * mask
            gt_masked = gt_image * mask

            view_id = view.view
            # metrics - compute for all three settings
            if not args.no_metrics:
                # 1. Full image metrics (no mask)
                try:
                    # Create a full mask (all ones) for consistent metric computation
                    full_mask = torch.ones_like(rendering[0:1], dtype=torch.float32)
                    psnr_val_full = masked_psnr(rendering, gt_image, full_mask)
                except Exception as e:
                    print(f"Error computing full PSNR: {e}")
                    psnr_val_full = float('nan')
                try:
                    full_mask = torch.ones_like(rendering[0:1], dtype=torch.float32)
                    ssim_val_full = masked_ssim(rendering, gt_image, full_mask)
                except Exception as e:
                    print(f"Error computing full SSIM: {e}")
                    ssim_val_full = float('nan')
                try:
                    lpips_val_full = masked_lpips(lpips_fn, rendering, gt_image, None)
                except Exception as e:
                    print(f"Error computing full LPIPS: {e}")
                    lpips_val_full = float('nan')

                psnr_dict_full[view_id].append(psnr_val_full)
                ssim_dict_full[view_id].append(ssim_val_full)
                lpips_dict_full[view_id].append(lpips_val_full)
                
                # 2. Foreground and 3. Background metrics if seg_mask is used
                if use_seg_mask:
                    # compute metrics over mask region (foreground)
                    try:
                        psnr_val_fg = masked_psnr(rendering, gt_image, mask)
                    except Exception:
                        psnr_val_fg = float('nan')
                    try:
                        ssim_val_fg = masked_ssim(rendering, gt_image, mask)
                    except Exception:
                        ssim_val_fg = float('nan')
                    try:
                        lpips_val_fg = masked_lpips(lpips_fn, rendering, gt_image, mask)
                    except Exception:
                        lpips_val_fg = float('nan')

                    psnr_dict_fg[view_id].append(psnr_val_fg)
                    ssim_dict_fg[view_id].append(ssim_val_fg)
                    lpips_dict_fg[view_id].append(lpips_val_fg)
                    
                    # invert mask for background
                    mask_bg = 1.0 - mask
                    try:
                        psnr_val_bg = masked_psnr(rendering, gt_image, mask_bg)
                    except Exception:
                        psnr_val_bg = float('nan')
                    try:
                        ssim_val_bg = masked_ssim(rendering, gt_image, mask_bg)
                    except Exception:
                        ssim_val_bg = float('nan')
                    try:
                        lpips_val_bg = masked_lpips(lpips_fn, rendering, gt_image, mask_bg)
                    except Exception:
                        lpips_val_bg = float('nan')
                    
                    psnr_dict_bg[view_id].append(psnr_val_bg)
                    ssim_dict_bg[view_id].append(ssim_val_bg)
                    lpips_dict_bg[view_id].append(lpips_val_bg)

                if extrapolate:
                    pred_dict[view_id].append((rendering.cpu(), fid.item()))
                    gt_dict[view_id].append((gt_image.cpu(), fid.item()))

            # save images controlled by args - save all three settings
            if args.save_images and (fid.item() > args.save_fid_threshold):
                # Always save full image
                torchvision.utils.save_image(rendering, os.path.join(render_path_full, f"view{view_id}_{view.image_name}.jpg"))
                torchvision.utils.save_image(gt_image, os.path.join(gts_path_full, f"view{view_id}_{view.image_name}.jpg"))
                
                if use_seg_mask:
                    # save foreground
                    torchvision.utils.save_image(render_masked, os.path.join(render_path_fg, f"view{view_id}_{view.image_name}.jpg"))
                    torchvision.utils.save_image(gt_masked, os.path.join(gts_path_fg, f"view{view_id}_{view.image_name}.jpg"))
                    # save background
                    mask_bg = 1.0 - mask
                    render_masked_bg = rendering * mask_bg
                    gt_masked_bg = gt_image * mask_bg
                    torchvision.utils.save_image(render_masked_bg, os.path.join(render_path_bg, f"view{view_id}_{view.image_name}.jpg"))
                    torchvision.utils.save_image(gt_masked_bg, os.path.join(gts_path_bg, f"view{view_id}_{view.image_name}.jpg"))

            # free view memory if possible
            try:
                view.load2device('cpu')
            except Exception:
                pass

    # handle extrapolate Fourier eval if requested
    if extrapolate:
        if args.no_metrics:
            # return empty Fourier dicts to keep signature consistent
            if use_seg_mask:
                return psnr_dict_full, ssim_dict_full, lpips_dict_full, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            else:
                return psnr_dict_full, ssim_dict_full, lpips_dict_full, {}, {}, {}, {}

        Fourier_Phase_Similarity = defaultdict(list)
        Fourier_FFT_Low_Freq_Energy_Ratio = defaultdict(list)
        Fourier_Color_Tune_Sim = defaultdict(list)
        Fourier_Spectral_Realsm = defaultdict(list)

        for key, value in pred_dict.items():
            pred_dict[key] = sorted(pred_dict[key], key=lambda x: x[1])
            gt_dict[key] = sorted(gt_dict[key], key=lambda x: x[1])
            pred_cpu = [item[0] for item in pred_dict[key]]
            gt_cpu = [item[0] for item in gt_dict[key]]
            pred_gpu = [tensor.to('cuda') for tensor in pred_cpu]
            gt_gpu = [tensor.to('cuda') for tensor in gt_cpu]
            pred_batch = torch.stack(pred_gpu).unsqueeze(0)  # (1, T, C, H, W)
            gt_batch = torch.stack(gt_gpu).unsqueeze(0)
            batch = {"gt": gt_batch, "output": pred_batch, "captions": ["None"]}
            results = evaluator.evaluate(batch=batch)
            Fourier_Phase_Similarity[key].append(results['Phase_Similarity'])
            Fourier_FFT_Low_Freq_Energy_Ratio[key].append(results['FFT_Low_Freq_Energy_Ratio'])
            Fourier_Color_Tune_Sim[key].append(results['Color_Tune_Sim'])
            Fourier_Spectral_Realsm[key].append(results['Spectral_Realsm'])
            # cleanup
            del pred_batch, gt_batch, pred_gpu, gt_gpu
            torch.cuda.empty_cache()

        if use_seg_mask:
            return (psnr_dict_full, ssim_dict_full, lpips_dict_full,
                    psnr_dict_fg, ssim_dict_fg, lpips_dict_fg,
                    psnr_dict_bg, ssim_dict_bg, lpips_dict_bg,
                    Fourier_Phase_Similarity, Fourier_FFT_Low_Freq_Energy_Ratio, Fourier_Color_Tune_Sim, Fourier_Spectral_Realsm)
        else:
            return (psnr_dict_full, ssim_dict_full, lpips_dict_full,
                    Fourier_Phase_Similarity, Fourier_FFT_Low_Freq_Energy_Ratio, Fourier_Color_Tune_Sim, Fourier_Spectral_Realsm)

    if use_seg_mask:
        return (psnr_dict_full, ssim_dict_full, lpips_dict_full,
                psnr_dict_fg, ssim_dict_fg, lpips_dict_fg,
                psnr_dict_bg, ssim_dict_bg, lpips_dict_bg)
    else:
        return psnr_dict_full, ssim_dict_full, lpips_dict_full


def compute_mean_metrics(metric_dict):
    return {
        'per_view': {k: np.mean(v) for k, v in metric_dict.items()},
        'overall_mean': np.mean([np.mean(v) for v in metric_dict.values()]) if len(metric_dict) > 0 else float('nan')
    }


def split_metrics_by_fid(metric_dict, fid_mapping):
    trainingview = []
    novelview = []
    for view_id, values in metric_dict.items():
        if fid_mapping.get(view_id) == 'train':
            trainingview.extend(values)
        else:
            novelview.extend(values)
    return (np.mean(trainingview) if len(trainingview) else float('nan'),
            np.mean(novelview) if len(novelview) else float('nan'))


def render_compute_metrics(dataset: ModelParams, iteration: int, pipeline: PipelineParams,
                           skip_train: bool, skip_val: bool, skip_test: bool,
                           mode: str, args=None, static_threshold=0.01, fps=60):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        print("source_path PATH:!!!!!!!!!!!",dataset.source_path)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        deform = DeformModel(dataset.is_blender, dataset.is_6dof, max_time=dataset.max_time, vel_start_time=0)
        deform.load_weights(dataset.model_path)

        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        # determine dt from dataset (fallback dt)
        dt = 0.01

        use_seg_mask = getattr(dataset, 'seg_mask', False)
        
        if not skip_train:
            train_result = render_compute_metrics_oneSplit(
                dataset.model_path, dataset.load2gpu_on_the_fly, dataset.is_6dof, "train", scene.loaded_iter,
                scene.getTrainCameras(), gaussians, pipeline, background, deform, args,
                static_threshold, dt=dt, extrapolate=False)
            if use_seg_mask and len(train_result) == 9:
                train_psnr_dict_full, train_ssim_dict_full, train_lpips_dict_full, train_psnr_dict_fg, train_ssim_dict_fg, train_lpips_dict_fg, train_psnr_dict_bg, train_ssim_dict_bg, train_lpips_dict_bg = train_result
            else:
                train_psnr_dict_full, train_ssim_dict_full, train_lpips_dict_full = train_result[:3]
                train_psnr_dict_fg = train_ssim_dict_fg = train_lpips_dict_fg = {}
                train_psnr_dict_bg = train_ssim_dict_bg = train_lpips_dict_bg = {}
        else:
            train_psnr_dict_full = train_ssim_dict_full = train_lpips_dict_full = {}
            train_psnr_dict_fg = train_ssim_dict_fg = train_lpips_dict_fg = {}
            train_psnr_dict_bg = train_ssim_dict_bg = train_lpips_dict_bg = {}
        if not skip_val:
            val_result = render_compute_metrics_oneSplit(
                dataset.model_path, dataset.load2gpu_on_the_fly, dataset.is_6dof, "val", scene.loaded_iter,
                scene.getValCameras(), gaussians, pipeline, background, deform, args,
                static_threshold, dt=dt, extrapolate=False)
            if use_seg_mask and len(val_result) == 9:
                val_psnr_dict_full, val_ssim_dict_full, val_lpips_dict_full, val_psnr_dict_fg, val_ssim_dict_fg, val_lpips_dict_fg, val_psnr_dict_bg, val_ssim_dict_bg, val_lpips_dict_bg = val_result
            else:
                val_psnr_dict_full, val_ssim_dict_full, val_lpips_dict_full = val_result[:3]
                val_psnr_dict_fg = val_ssim_dict_fg = val_lpips_dict_fg = {}
                val_psnr_dict_bg = val_ssim_dict_bg = val_lpips_dict_bg = {}
        else:
            val_psnr_dict_full = val_ssim_dict_full = val_lpips_dict_full = {}
            val_psnr_dict_fg = val_ssim_dict_fg = val_lpips_dict_fg = {}
            val_psnr_dict_bg = val_ssim_dict_bg = val_lpips_dict_bg = {}
        if not skip_test:
            test_result = render_compute_metrics_oneSplit(
                dataset.model_path, dataset.load2gpu_on_the_fly, dataset.is_6dof, "test", scene.loaded_iter,
                scene.getTestCameras(), gaussians, pipeline, background, deform, args,
                static_threshold, dt=dt, extrapolate=True)
            # test_result may contain Fourier dicts and background metrics
            if use_seg_mask and len(test_result) == 13:
                test_psnr_dict_full, test_ssim_dict_full, test_lpips_dict_full, test_psnr_dict_fg, test_ssim_dict_fg, test_lpips_dict_fg, test_psnr_dict_bg, test_ssim_dict_bg, test_lpips_dict_bg, Fourier_Phase_Similarity, Fourier_FFT_Low_Freq_Energy_Ratio, Fourier_Color_Tune_Sim, Fourier_Spectral_Realsm = test_result
            elif len(test_result) == 7:
                test_psnr_dict_full, test_ssim_dict_full, test_lpips_dict_full, Fourier_Phase_Similarity, Fourier_FFT_Low_Freq_Energy_Ratio, Fourier_Color_Tune_Sim, Fourier_Spectral_Realsm = test_result
                test_psnr_dict_fg = test_ssim_dict_fg = test_lpips_dict_fg = {}
                test_psnr_dict_bg = test_ssim_dict_bg = test_lpips_dict_bg = {}
            elif use_seg_mask and len(test_result) == 9:
                test_psnr_dict_full, test_ssim_dict_full, test_lpips_dict_full, test_psnr_dict_fg, test_ssim_dict_fg, test_lpips_dict_fg, test_psnr_dict_bg, test_ssim_dict_bg, test_lpips_dict_bg = test_result
                Fourier_Phase_Similarity = Fourier_FFT_Low_Freq_Energy_Ratio = Fourier_Color_Tune_Sim = Fourier_Spectral_Realsm = {}
            else:
                test_psnr_dict_full, test_ssim_dict_full, test_lpips_dict_full = test_result[:3]
                test_psnr_dict_fg = test_ssim_dict_fg = test_lpips_dict_fg = {}
                test_psnr_dict_bg = test_ssim_dict_bg = test_lpips_dict_bg = {}
                Fourier_Phase_Similarity = Fourier_FFT_Low_Freq_Energy_Ratio = Fourier_Color_Tune_Sim = Fourier_Spectral_Realsm = {}
        else:
            test_psnr_dict_full = test_ssim_dict_full = test_lpips_dict_full = {}
            test_psnr_dict_fg = test_ssim_dict_fg = test_lpips_dict_fg = {}
            test_psnr_dict_bg = test_ssim_dict_bg = test_lpips_dict_bg = {}
            Fourier_Phase_Similarity = Fourier_FFT_Low_Freq_Energy_Ratio = Fourier_Color_Tune_Sim = Fourier_Spectral_Realsm = {}

        # build view mapping for training vs novel views
        train_views = set(v.view for v in scene.getTrainCameras())
        view_mapping = {cam.view: ('train' if cam.view in train_views else 'val') for cam in scene.getTestCameras()}

        output_dict = {
            'psnr_full': {
                'train': compute_mean_metrics(train_psnr_dict_full),
                'val': compute_mean_metrics(val_psnr_dict_full),
                'test': compute_mean_metrics(test_psnr_dict_full),
            },
            'ssim_full': {
                'train': compute_mean_metrics(train_ssim_dict_full),
                'val': compute_mean_metrics(val_ssim_dict_full),
                'test': compute_mean_metrics(test_ssim_dict_full),
            },
            'lpips_full': {
                'train': compute_mean_metrics(train_lpips_dict_full),
                'val': compute_mean_metrics(val_lpips_dict_full),
                'test': compute_mean_metrics(test_lpips_dict_full),
            },
            'Fourier_Phase_Similarity': {'test': compute_mean_metrics(Fourier_Phase_Similarity)},
            'Fourier_FFT_Low_Freq_Energy_Ratio': {'test': compute_mean_metrics(Fourier_FFT_Low_Freq_Energy_Ratio)},
            'Fourier_Color_Tune_Sim': {'test': compute_mean_metrics(Fourier_Color_Tune_Sim)},
            'Fourier_Spectral_Realsm': {'test': compute_mean_metrics(Fourier_Spectral_Realsm)}
        }
        
        # Add foreground and background metrics if seg_mask is used
        if use_seg_mask:
            output_dict['psnr_foreground'] = {
                'train': compute_mean_metrics(train_psnr_dict_fg),
                'val': compute_mean_metrics(val_psnr_dict_fg),
                'test': compute_mean_metrics(test_psnr_dict_fg),
            }
            output_dict['ssim_foreground'] = {
                'train': compute_mean_metrics(train_ssim_dict_fg),
                'val': compute_mean_metrics(val_ssim_dict_fg),
                'test': compute_mean_metrics(test_ssim_dict_fg),
            }
            output_dict['lpips_foreground'] = {
                'train': compute_mean_metrics(train_lpips_dict_fg),
                'val': compute_mean_metrics(val_lpips_dict_fg),
                'test': compute_mean_metrics(test_lpips_dict_fg),
            }
            output_dict['psnr_background'] = {
                'train': compute_mean_metrics(train_psnr_dict_bg),
                'val': compute_mean_metrics(val_psnr_dict_bg),
                'test': compute_mean_metrics(test_psnr_dict_bg),
            }
            output_dict['ssim_background'] = {
                'train': compute_mean_metrics(train_ssim_dict_bg),
                'val': compute_mean_metrics(val_ssim_dict_bg),
                'test': compute_mean_metrics(test_ssim_dict_bg),
            }
            output_dict['lpips_background'] = {
                'train': compute_mean_metrics(train_lpips_dict_bg),
                'val': compute_mean_metrics(val_lpips_dict_bg),
                'test': compute_mean_metrics(test_lpips_dict_bg),
            }

        # add training/novel view means for test - full image
        output_dict['psnr_full']['trainingview_test_mean'], output_dict['psnr_full']['novelview_test_mean'] = split_metrics_by_fid(test_psnr_dict_full, view_mapping)
        output_dict['ssim_full']['trainingview_test_mean'], output_dict['ssim_full']['novelview_test_mean'] = split_metrics_by_fid(test_ssim_dict_full, view_mapping)
        output_dict['lpips_full']['trainingview_test_mean'], output_dict['lpips_full']['novelview_test_mean'] = split_metrics_by_fid(test_lpips_dict_full, view_mapping)
        
        if use_seg_mask:
            output_dict['psnr_foreground']['trainingview_test_mean'], output_dict['psnr_foreground']['novelview_test_mean'] = split_metrics_by_fid(test_psnr_dict_fg, view_mapping)
            output_dict['ssim_foreground']['trainingview_test_mean'], output_dict['ssim_foreground']['novelview_test_mean'] = split_metrics_by_fid(test_ssim_dict_fg, view_mapping)
            output_dict['lpips_foreground']['trainingview_test_mean'], output_dict['lpips_foreground']['novelview_test_mean'] = split_metrics_by_fid(test_lpips_dict_fg, view_mapping)
            output_dict['psnr_background']['trainingview_test_mean'], output_dict['psnr_background']['novelview_test_mean'] = split_metrics_by_fid(test_psnr_dict_bg, view_mapping)
            output_dict['ssim_background']['trainingview_test_mean'], output_dict['ssim_background']['novelview_test_mean'] = split_metrics_by_fid(test_ssim_dict_bg, view_mapping)
            output_dict['lpips_background']['trainingview_test_mean'], output_dict['lpips_background']['novelview_test_mean'] = split_metrics_by_fid(test_lpips_dict_bg, view_mapping)

        # write JSON
        out_file = os.path.join(args.model_path, 'metrics_summary.json')
        with open(out_file, 'w') as f:
            json.dump(output_dict, f, indent=4)
        print(f"Metrics summary saved to {out_file}")


if __name__ == '__main__':
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument('--iteration', default=-1, type=int)
    parser.add_argument('--skip_train', action='store_true')
    parser.add_argument('--skip_val', action='store_true')
    parser.add_argument('--skip_test', action='store_true')
    parser.add_argument('--quiet', action='store_true')
    parser.add_argument('--mode', default='render', choices=['render', 'time', 'view', 'all', 'pose', 'original'])
    parser.add_argument('--static_threshold', default=0.01, type=float)
    parser.add_argument('--fps', type=int, default=60)
    parser.add_argument('--seg_mask_threshold', type=float, default=127, help='Threshold for segmentation mask (pixels > threshold considered foreground)')
    # new control flags
    parser.add_argument('--no_metrics', action='store_true', help='Do not compute metrics')
    parser.add_argument('--save_images', action='store_true', help='Save rendered images when fid > threshold')
    parser.add_argument('--save_fid_threshold', type=float, default=0, help='fid threshold for saving images')

    args = get_combined_args(parser)
    print('Render and evaluate', args.model_path)
    # ensure reproducibility
    from utils.general_utils import safe_state
    safe_state(args.quiet)

    render_compute_metrics(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_val, args.skip_test, args.mode, args=args, static_threshold=args.static_threshold, fps=args.fps)
