output=output
scenes=(
    "1-1_4-1_4-2_Office_sequence"
    "1-1_ModernHouse_chenghu_sequence"
    # "1-2_Factory_shouwang_sequence"
    # "3-1_10_17_ModernHouse_sequence"
    # "5-1_8-1_15-2_Office_sequence"
)
cuda_id=1
# 遍历每个场景并执行训练脚本
for exp in "${scenes[@]}"; do
    CUDA_VISIBLE_DEVICES=${cuda_id} python train.py -s "${scene}" -m "output/${dir_name}/${round_name}/${scene_name}" --is_blender --max_time 0.45 --densify_grad_threshold 0.00025 --iterations 25000
    CUDA_VISIBLE_DEVICES=${cuda_id} python render_eval.py -m "output/${dir_name}/${round_name}/${scene_name}" --is_blender --mode render --max_time 0.45 
    # python metrics.py -m $output/$exp --s test
    # python metrics.py -m $output/$exp --s val
done

