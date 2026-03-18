#!/bin/bash

# Simple runner to test `render_eval.py` on a single scene
# - saves images for later inspection
# - computes metrics (PSNR/SSIM/LPIPS + Fourier when applicable)

set -e

# scene path (use one existing scene from the project)
SCENE_PATH="/media/SSD/siyuan/NGV_GVFi/Def3G/output/disk3_test/ThirdRound/3-1_5-1_15-3_CigarRoom_sequence"

# CUDA device to use
CUDA_ID=8

scene_name=$(basename "$SCENE_PATH")
round_name=$(basename "$(dirname "$SCENE_PATH")")
dir_name=$(basename "$(dirname "$(dirname "$SCENE_PATH")")")

echo "Running render_eval on scene: $scene_name"

CUDA_VISIBLE_DEVICES=${CUDA_ID} python render_eval.py \
    -m "output/${dir_name}/${round_name}/${scene_name}" \
    --mode render \
    --max_time 0.45 \
    --iteration 25000 \
    --save_images \
    --save_fid_threshold 0

echo "Done. Check output/…/ours_25000/renders and .../gt for saved images and metrics_summary.json at model root."
