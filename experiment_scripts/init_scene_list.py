#!/usr/bin/env python3
"""
初始化脚本：列出所有场景并创建必要的列表文件
用法: python init_scene_list.py [output_dir]
"""

import os
import sys
from pathlib import Path

# 获取脚本所在目录
SCRIPT_DIR = Path(__file__).parent.resolve()

# 输出目录，默认为脚本所在目录
OUTPUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else SCRIPT_DIR

# 定义场景根目录
SCENE_ROOTS = [
    "/media/SSD/siyuan/FreeGave/PhysicsBenchmark/mini_subset/Test/SinglePhysics",
    "/media/SSD/siyuan/FreeGave/PhysicsBenchmark/mini_subset/Test/DoublePhysics",
    "/media/SSD/siyuan/FreeGave/PhysicsBenchmark/mini_subset/Test/TriplePhysics",
]

# 输出文件路径
ALL_SCENES_TXT = OUTPUT_DIR / "all_scenes.txt"
INCOMPLETE_TXT = OUTPUT_DIR / "incomplete.txt"
COMPLETE_TXT = OUTPUT_DIR / "complete.txt"
PROCESSING_TXT = OUTPUT_DIR / "processing.txt"
LOG_DIR = OUTPUT_DIR / "logs"


def main():
    # 创建输出目录和日志目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Scanning scenes from root directories ===")

    all_scenes = []

    for root in SCENE_ROOTS:
        root_path = Path(root)
        if not root_path.is_dir():
            print(f"[WARN] Directory not found: {root}")
            continue

        print(f"Scanning: {root}")
        
        # 获取直接子文件夹（depth=1），排序
        subdirs = sorted([d for d in root_path.iterdir() if d.is_dir()])
        
        for scene_dir in subdirs:
            all_scenes.append(str(scene_dir))
            print(f"  Found: {scene_dir.name}")

    print(f"\n=== Total scenes found: {len(all_scenes)} ===")

    # 写入 all_scenes.txt
    with open(ALL_SCENES_TXT, 'w') as f:
        for scene in all_scenes:
            f.write(scene + '\n')

    # 初始化 incomplete.txt 为 all_scenes.txt 的副本
    with open(INCOMPLETE_TXT, 'w') as f:
        for scene in all_scenes:
            f.write(scene + '\n')

    # 创建空的 complete.txt 和 processing.txt
    COMPLETE_TXT.touch()
    PROCESSING_TXT.touch()
    
    # 清空内容（如果文件已存在）
    with open(COMPLETE_TXT, 'w') as f:
        pass
    with open(PROCESSING_TXT, 'w') as f:
        pass

    print("")
    print("Created files:")
    print(f"  All scenes:   {ALL_SCENES_TXT}")
    print(f"  Incomplete:   {INCOMPLETE_TXT}")
    print(f"  Complete:     {COMPLETE_TXT}")
    print(f"  Processing:   {PROCESSING_TXT}")
    print(f"  Logs dir:     {LOG_DIR}")
    print("")
    print(f"Initialization complete. Total scenes: {len(all_scenes)}")


if __name__ == "__main__":
    main()
