# render_eval.py 使用说明
（render_compute_metrics.py , render_modified , render.py 都是旧版本）
本文件说明新增加的 `render_eval.py`（位于仓库根目录）如何使用，并对核心函数 `render_compute_metrics_oneSplit` 给出详细文档。

## 概述
- `render_eval.py` 基于原来的 `render_compute_metrics.py` 实现，整合了渲染与评估（PSNR/SSIM/LPIPS/四ier-time 指标）的功能。
- 提供 CLI 参数用于：启用/禁用指标计算、选择是否保存渲染图片、以及控制保存条件（fid 阈值）。

该脚本不会修改现有文件；它会在模型目录下（`{model_path}/{split}/ours_{iteration}/`）写入 `renders/`、`gt/`（若启用保存）以及在 `args.model_path` 下写入最终的 `metrics_summary.json`。

## 先决条件 / 依赖
- Python 环境（与仓库其余脚本相同）
- CUDA 可用（脚本默认在 GPU 上运行）
- 安装依赖（仓库已有 `requirements.txt`）：确保安装 `torch`, `einops`, `imageio`, `lpips`, `tqdm`, `torchvision` 等

## 运行方式（示例）
- 仅计算指标（默认行为）
```
python render_eval.py --iteration 1000
```

- 只渲染但不计算指标
```
python render_eval.py --iteration 1000 --no_metrics
```

- 在渲染过程中保存图像（仅保存当 `fid > save_fid_threshold` 时）
```
python render_eval.py --iteration 1000 --save_images --save_fid_threshold 0.5
```

其他重要参数：
- `--iteration` (int, default: -1)  
  模型迭代号，用于输出目录命名（例如 `ours_{iteration}`）。

- `--skip_train` (flag, default: False)  
  若设置则跳过 train 拆分的渲染/评估。

- `--skip_val` (flag, default: False)  
  若设置则跳过 val 拆分的渲染/评估。

- `--skip_test` (flag, default: False)  
  若设置则跳过 test 拆分的渲染/评估。

- `--quiet` (flag, default: False)  
  控制最小化日志（用于 `safe_state` 以保证可复现性）。

- `--mode` (str, default: `'render'`)  
  渲染模式，选项：`render`、`time`、`view`、`all`、`pose`、`original`。

- `--static_threshold` (float, default: 0.01)  
  判定 Gaussian 点为“静止”的阈值（影响时间变形计算）。

- `--fps` (int, default: 60)  
  插值/时间渲染相关的帧率参数。

- `--no_metrics` (flag, default: False)  
  若设置则跳过所有指标计算（PSNR / SSIM / LPIPS / Fourier-time 评估）。

- `--save_images` (flag, default: False)  
  若设置则按阈值保存渲染图像与对应 GT（保存路径为 `{model_path}/{split}/ours_{iteration}/renders` 与 `.../gt`）。

- `--save_fid_threshold` (float, default: 1.0)  
  与 `--save_images` 配合使用；仅当 `fid.item() > save_fid_threshold` 时才保存该视图的渲染（示例：设为 `0.5` 则保存后半段）。

输出位置（示例）
- 渲染图像（若启用）写入： `{model_path}/{split}/ours_{iteration}/renders/` 和 `{model_path}/{split}/ours_{iteration}/gt/`。
- 指标汇总写入： `{args.model_path}/metrics_summary.json`。

---

## `render_compute_metrics_oneSplit` 详细说明

函数原型（在 `render_eval.py`）：

```
render_compute_metrics_oneSplit(model_path, load2gpu_on_the_fly, is_6dof,
                                name, iteration, views, gaussians, pipeline,
                                background, deform, args,
                                static_threshold=0.01, dt=0.01, extrapolate=False)
```

参数说明：
- `model_path` (str): 模型/输出根目录（脚本将相对于此路径创建 `ours_{iteration}` 文件夹）。
- `load2gpu_on_the_fly` (bool): 是否为每个 `view` 在渲染前加载数据到 GPU（原仓库为按需加载以节省内存）。
- `is_6dof` (bool): Gaussians 渲染接口中的相机/物体自由度标志（原仓库统一使用）。
- `name` (str): 数据集拆分名称（`train` / `val` / `test`）。
- `iteration` (int): 模型迭代号（用于组织输出目录）。
- `views` (list of View objects): 要渲染/评估的视角列表（通常由 `Scene.get*Cameras()` 返回）。每个 `view` 需包含属性：`fid`、`original_image`、`image_name`、`view`（id）、以及可选的 `depth` / `seg` 等。
- `gaussians` (GaussianModel): 高斯场模型实例（提供 `get_xyz`, `get_rotation`, `get_scaling`, `get_deform_code` 等属性）。
- `pipeline` (PipelineParams): 渲染流水线参数（传入 `render(...)`）。
- `background` (torch.Tensor): 背景颜色张量（在 GPU 上）。
- `deform` (DeformModel): 变形模型（提供 `step(...)` 接口）。
- `args` (argparse Namespace): 全局运行参数对象（用于读取 `--no_metrics`, `--save_images`, `--save_fid_threshold`, 可选 `max_depth`, `seg_mask` 等）。
- `static_threshold` (float): 判定点是否静止的阈值（越小越严格）。
- `dt` (float): 传递给 `deform.step` 的时间步长（取决于 fps/total_frames）。
- `extrapolate` (bool): 当为 `True` 时，为 test_split 启用时间序列（extrapolate）评估，会收集按 fid 排序的预测序列并送入 `evaluator.evaluate()` 以计算 Fourier 指标。

返回值：
- 若 `extrapolate == False` ：返回 `(psnr_dict, ssim_dict, lpips_dict)`。
  - `*_dict` 是 dict: { view_id: [val_per_view_image, ...] }
- 若 `extrapolate == True`：返回 `(psnr_dict, ssim_dict, lpips_dict, Fourier_Phase_Similarity, Fourier_FFT_Low_Freq_Energy_Ratio, Fourier_Color_Tune_Sim, Fourier_Spectral_Realsm)`。
  - Fourier 返回值均为 dict: { view_id: [metric_per_sequence, ...] }

函数内部行为（概要）：
1. 使用 `compute_motion_mask`（在 `render_eval.py` 内）判断哪些点随时间移动（减少调用 `deform.step` 的开销）。
2. 为静态点预计算在 t=0 的 d_xyz/d_rotation/d_scaling。
3. 遍历 `views`，对 motion 点按当前 `fid` 调用 `deform.step` 得到局部变形，并调用 `render(...)` 得到 `rendering`（torch.Tensor）。
4. 根据 `args.max_depth` 或 `args.seg_mask`（如果存在）对渲染和 gt 做 mask。
5. 如果 `args.no_metrics` 为 False，则计算并累积：PSNR、SSIM、LPIPS（LPIPS 使用 `lpips.LPIPS(net='alex')`）。
6. 如果 `args.save_images` 为 True 且 `fid > args.save_fid_threshold`，则保存 `render_masked` 与 `gt_masked` 到 `{model_path}/{name}/ours_{iteration}/renders/` 与 `.../gt/`。
7. 若 `extrapolate`：函数会把按 fid 排序的序列（pred 与 gt）从 CPU 转到 GPU，stack 成 `(1, T, C, H, W)` 的 batch 并调用 `evaluator.evaluate(batch=...)` 来得到 Fourier 指标。

注意事项与细节
- `views` 中的 `fid` 期望为 tensor（通常范围 [0,1]），`save_fid_threshold` 用 `fid.item()` 与其比较。
- LPIPS 输入范围：当前实现直接将 `render_masked` 与 `gt_masked`（0..1 float）送入 LPIPS；若你在其他环节对图像做过范围变换，请确保 LPIPS 接受的输入在正确范围（多数 LPIPS 版本接受在 [-1,1] 或 [0,1]，请基于你环境确认）。
- 内存：extrapolate 时会把序列张量移动到 GPU 并 `stack`，这可能消耗大量显存。若出现 OOM，请降低采样长度或在 CPU 上分批计算（或改为只保存预测序列再离线评估）。
- 若设置 `--no_metrics`，函数仍会返回 psnr/ssim/lpips 的空字典（以及空的 Fourier 字典），以便上层调用不至于因返回值结构变化而报错。

错误排查建议
- 如果脚本在 `draw_cameras`、`rotation_to_quaternion` 等函数处报错，说明你在使用某些插值渲染（`interpolate_*`）相关功能时缺少对应工具函数（这些函数在仓库其他模块中定义，或需额外导入）。
- 当 `lpips` 报错时，检查 LPIPS 是否已正确安装并且 GPU 可用。

开发者提示
- 若想默认保存后半段渲染（类似 `render_modified.py` 中的阈值 0.5），可以将 `--save_fid_threshold` 的默认值改为 `0.5` 或直接在命令行传入该值。
- 若需要更细粒度的评估（例如只对 motion 区域评估）可以在 `render_compute_metrics_oneSplit` 中修改 `mask` 构造逻辑。

---

如果需要，我可以：
- 把 README 翻译成英文版；
- 把 `save_fid_threshold` 默认改为 `0.5` 并提交补丁；
- 帮你做一次 smoke run（若你允许我们运行脚本并提供少量数据）。

欢迎告诉我下一步要怎么做。
