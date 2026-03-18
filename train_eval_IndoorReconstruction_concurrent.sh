#!/bin/bash
# Round-robin 分配 GPU 给多个组中的 scenes（通过 add_group 注册每个组）
# 用法示例见脚本底部的 add_group 调用
set -euo pipefail

# 指定可用 GPU 列表（修改为你的显卡 id）
GPU_LIST=(7)
NUM_GPU_IDS=${#GPU_LIST[@]}
if [ "$NUM_GPU_IDS" -eq 0 ]; then
    echo "GPU_LIST 为空，请在脚本顶部定义可用 GPU id，例如 GPU_LIST=(0 1 2)" >&2
    exit 1
fi
echo "Using GPU indices: ${GPU_LIST[*]}"

# 全局容器（由 add_group 填充）
GLOBAL_SCENES=()
GLOBAL_OUTS=()

# add_group OUTPUT_DIR scene1 [scene2 ...]
# 或者 add_group OUTPUT_DIR @scene_list_file（scene_list_file 中每行是一个 scene 路径）
add_group() {
    if [ $# -lt 2 ]; then
        echo "add_group 用法: add_group OUTPUT_DIR scene1 [scene2 ...] 或 add_group OUTPUT_DIR @scene_list_file" >&2
        return 1
    fi
    outroot="$1"
    shift

    mkdir -p "$outroot" || { echo "无法创建输出目录: $outroot" >&2; return 1; }

    # 如果第一个参数以 @ 开头，读取文件中每行作为 scene 路径
    if [[ "$1" == @* ]]; then
        file="${1#@}"
        if [ ! -f "$file" ]; then
            echo "场景列表文件不存在: $file" >&2
            return 1
        fi
        while IFS= read -r line || [ -n "$line" ]; do
            scene_path="${line%%#*}"   # 支持行内注释 #，截断注释
            scene_path="$(echo "$scene_path" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')" # trim
            [ -z "$scene_path" ] && continue
            if [ ! -d "$scene_path" ]; then
                echo "Scene not found, skipping: $scene_path" >&2
                continue
            fi
            scene_name=$(basename "$scene_path")
            GLOBAL_SCENES+=("$scene_path")
            GLOBAL_OUTS+=("$outroot/$scene_name")
        done < "$file"
        return 0
    fi

    # 否则把后面的参数当作 scene 路径逐个加入
    for scene_path in "$@"; do
        if [ ! -d "$scene_path" ]; then
            echo "Scene not found, skipping: $scene_path" >&2
            continue
        fi
        scene_name=$(basename "$scene_path")
        GLOBAL_SCENES+=("$scene_path")
        GLOBAL_OUTS+=("$outroot/$scene_name")
    done
}

# 你在这里添加组（示例），按需修改或删除
# 示例 1：直接列出 scenes
# add_group "output/Indoor_Reconstruction/10cam_30_60" "/path/to/sceneA" "/path/to/sceneB"

# 示例 2：从文件读取场景列表（文件每行一个路径）
# add_group "output/Indoor_Reconstruction/10cam_35_55" "@scenes_35_55.txt"

# =========== 在此处添加你的组 =============
# 举例（请改成你实际路径或添加更多 add_group 调用）
add_group "output/Indoor_Reconstruction/10cam_30_60_diaganal_visibility" \
    /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_30_60/3-1_TelegraphRoom_modified_12Cam_30_60_woodfloor_sequence \
    /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_30_60/1-2_3-4_TelegraphRoom_modified_12Cam_30_60_woodfloor_sequence \
    /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_30_60/3-1_3-3_15-1_TelegraphRoom_modified_12Cam_30_60_woodfloor_sequence \
    /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_30_60/8-1_CigarRoom_bowen_modified_12Cam_30_60_sequence \
    /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_30_60/1-2_1-3_CigarRoom_modified_12Cam_30_60_sequence \
    /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_30_60/3-1_5-1_15-3_CigarRoom_modified_12Cam_30_60_sequence

# add_group "output/Indoor_Reconstruction/10cam_35_55" \
#     /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_35_55/8-1_CigarRoom_bowen_modified_12Cam_35_55_sequence \
    # /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_35_55/1-2_3-4_TelegraphRoom_modified_12Cam_35_55_woodfloor_sequence \
    # /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_35_55/3-1_3-3_15-1_TelegraphRoom_modified_12Cam_35_55_woodfloor_sequence \
    # /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_35_55/3-1_TelegraphRoom_modified_12Cam_35_55_woodfloor_sequence \
    # /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_35_55/1-2_1-3_CigarRoom_modified_12Cam_35_55_sequence \
    # /media/HDD2/siyuan/PhysicsBenchExperiments/Indoor_Reconstruction_Eval/10cam_35_55/3-1_5-1_15-3_CigarRoom_modified_12Cam_30_60_sequence \
    
# ==========================================

TOTAL=${#GLOBAL_SCENES[@]}
if [ "$TOTAL" -eq 0 ]; then
    echo "没有有效的 scenes 要处理。请使用 add_group 注册至少一个组和场景。" >&2
    exit 1
fi
echo "Collected $TOTAL scenes."

# 运行单个 scene 的逻辑（保持和你原来的 train 调用一致）
run_scene() {
    local scene="$1"
    local dest_dir="$2"
    local gpu="$3"

    local scene_name
    scene_name=$(basename "$scene")
    echo "=============================================="
    echo "Processing scene: $scene_name on GPU $gpu"
    echo "  scene-dir: $scene"
    echo "  out-dir:   $dest_dir"

    mkdir -p "$dest_dir"

    echo "-> Training..."
    CUDA_VISIBLE_DEVICES="$gpu" python train.py -s "$scene" -m "$dest_dir" --is_blender --max_time 0.45 --densify_grad_threshold 0.00025 --iterations 25000
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "[WARN] train.py failed for $scene_name (exit $rc). Skipping render step." >&2
        return
    fi

    # 如需渲染与评估，可取消下面注释
    echo "-> Rendering & Evaluating..."
    CUDA_VISIBLE_DEVICES="$gpu" python render_eval_mask.py -m "$dest_dir" --seg_mask --iteration 25000 --save_images --save_fid_threshold 0
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "[WARN] render_eval_mask.py failed for $scene_name (exit $rc)." >&2
    fi

    echo "Finished scene: $scene_name"
}

# 主循环：按全局索引分配 GPU（基于 GPU_LIST），使用锁目录确保单卡单任务
for idx in "${!GLOBAL_SCENES[@]}"; do
    scene="${GLOBAL_SCENES[$idx]}"
    dest="${GLOBAL_OUTS[$idx]}"

    sel_idx=$(( idx % NUM_GPU_IDS ))
    gpu="${GPU_LIST[$sel_idx]}"

    lock="/tmp/mg_gpu_lock_${gpu}"

    # 等待拿到锁（mkdir 原子操作）
    while ! mkdir "$lock" 2>/dev/null; do
        sleep 1
    done

    (
        trap 'rm -rf "$lock"' EXIT
        run_scene "$scene" "$dest" "$gpu"
    ) &

    sleep 0.1
done

wait
echo "All done."