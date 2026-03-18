#!/bin/bash
# 单元执行脚本：处理单个场景的训练和评估
# 用法: ./run_single_scene.sh <gpu_id> <scene_path> [output_base_dir]
#
# 参数:
#   gpu_id         - CUDA 设备编号
#   scene_path     - 场景数据文件夹的完整路径
#   output_base_dir- 输出根目录 (默认: output/mini_subset_exp)

set -euo pipefail

# 解析参数
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <gpu_id> <scene_path> [output_base_dir]"
    echo "Example: $0 0 /media/SSD/siyuan/FreeGave/PhysicsBenchmark/mini_subset/Test/SinglePhysics/scene1"
    exit 1
fi

GPU_ID="$1"
SCENE_PATH="$2"
OUTPUT_BASE="${3:-output/mini_subset_exp}"

# 获取场景名和父级目录名（用于分类）
SCENE_NAME=$(basename "$SCENE_PATH")
PARENT_NAME=$(basename "$(dirname "$SCENE_PATH")")  # e.g., SinglePhysics, DoublePhysics, TriplePhysics

# 输出目录
OUTPUT_DIR="${OUTPUT_BASE}/${PARENT_NAME}/${SCENE_NAME}"

# 脚本所在目录（用于定位项目根目录）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "=============================================="
echo "Scene:       $SCENE_NAME"
echo "Scene Path:  $SCENE_PATH"
echo "Output Dir:  $OUTPUT_DIR"
echo "GPU:         $GPU_ID"
echo "=============================================="

# 切换到项目目录
cd "$PROJECT_DIR"

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# ========== 训练阶段 ==========
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting training..."

CUDA_VISIBLE_DEVICES="$GPU_ID" python train.py \
    -s "$SCENE_PATH" \
    -m "$OUTPUT_DIR" \
    --is_blender \
    --max_time 0.45 \
    --physics_code 16 \
    --densify_grad_threshold 0.00025 \
    --iterations 25000

TRAIN_EXIT_CODE=$?

if [[ $TRAIN_EXIT_CODE -ne 0 ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [ERROR] Training failed with exit code $TRAIN_EXIT_CODE"
    exit $TRAIN_EXIT_CODE
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Training completed successfully."

# ========== 评估阶段 ==========
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting evaluation..."

CUDA_VISIBLE_DEVICES="$GPU_ID" python render_eval_mask.py \
    -m "$OUTPUT_DIR" \
    --iteration 25000 \
    --save_images \
    --seg_mask \
    --max_time 0.45 \
    --save_fid_threshold 0.9

EVAL_EXIT_CODE=$?

if [[ $EVAL_EXIT_CODE -ne 0 ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [ERROR] Evaluation failed with exit code $EVAL_EXIT_CODE"
    exit $EVAL_EXIT_CODE
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Evaluation completed successfully."
echo "=============================================="
echo "Scene $SCENE_NAME finished."
