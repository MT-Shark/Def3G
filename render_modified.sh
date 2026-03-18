#!/bin/bash

# ✅ 直接指定场景列表
scene_list=(
    "/media/SSD/siyuan/NGV_GVFi/Def3G/output/disk6_test/SecondRound/3-2_3-4_5-2_Office_sequence"
    "/media/SSD/siyuan/NGV_GVFi/Def3G/output/disk3_test/ThirdRound/3-1_5-1_15-3_CigarRoom_sequence"
    "/media/SSD/siyuan/NGV_GVFi/Def3G/output/disk3_test/ThirdRound/3-1_3-3_15-1_TelegraphRoom_sequence"
    "/media/SSD/siyuan/NGV_GVFi/Def3G/output/disk6_test/ThirdRound/4-2_5-1_15-1_Office_sequence"
)

# ✅ 指定 CUDA ID
cuda_id=0

# ✅ 遍历每个场景并执行渲染
for scene in "${scene_list[@]}"; do
    # 获取最后一级目录名称 scene_name 和倒数第二级目录名称 round_name
    scene_name=$(basename "$scene")
    round_name=$(basename "$(dirname "$scene")")
    dir_name=$(basename "$(dirname "$(dirname "$scene")")")  # diskX_test

    echo "Processing scene: $scene"

    CUDA_VISIBLE_DEVICES=${cuda_id} python render_modified.py \
        -m "output/${dir_name}/${round_name}/${scene_name}" \
        --mode render --max_time 0.45 --iteration 25000 --skip_train --skip_val

    echo "Finished scene: $scene"
    echo "-----------------------------"
done