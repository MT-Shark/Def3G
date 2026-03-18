#!/bin/bash

output=output/Indoor_Reconstruction/8cam_focal12
cuda_id=0

scenes=(
    /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/1-2_1-3_CigarRoom_modified_sequence
    # /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_focal18/1-2_3-4_TelegraphRoom_modified_12Cam_sequence
    # /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_focal18/3-1_3-3_15-1_TelegraphRoom_modified_12Cam_sequence
    # /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_focal18/3-1_5-1_15-3_CigarRoom_modified_12Cam_sequence
    # /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_focal18/3-1_TelegraphRoom_modified_12Cam_sequence
    # /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_focal18/8-1_CigarRoom_bowen_modified_12Cam_sequence
)

mkdir -p "$output"

for scene in "${scenes[@]}"; do
    [ -d "$scene" ] || continue

    scene_name=$(basename "$scene")
    dest_dir="$output/$scene_name"
    mkdir -p "$dest_dir"

    # CUDA_VISIBLE_DEVICES=${cuda_id} python train.py -s "$scene" -m "$dest_dir" --is_blender --max_time 0.45 --densify_grad_threshold 0.00025 --iterations 25000

    CUDA_VISIBLE_DEVICES=${cuda_id} python render_eval_mask.py -m "$dest_dir" --seg_mask --iteration 25000 --save_images --save_fid_threshold 0 
done

echo "All done."