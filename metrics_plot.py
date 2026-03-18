#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import json
from pathlib import Path
import os
from PIL import Image
import torch
import torchvision.transforms.functional as tf
from utils.loss_utils import ssim
# from lpipsPyTorch import lpips
import lpips
import json
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser
import cv2
import matplotlib.pyplot as plt

def readImages(renders_dir, gt_dir):
    renders = []
    gts = []
    image_names = []
    for fname in os.listdir(renders_dir):
        render = Image.open(renders_dir / fname)
        gt = Image.open(gt_dir / fname)
        renders.append(tf.to_tensor(render).unsqueeze(0)[:, :3, :, :].cuda())
        gts.append(tf.to_tensor(gt).unsqueeze(0)[:, :3, :, :].cuda())
        image_names.append(fname)
    return renders, gts, image_names


def half_res_image(image):
    img = image[0].cpu().numpy().transpose(1, 2, 0)
    img = cv2.resize(img, (image.shape[3] // 2, image.shape[2] // 2), interpolation=cv2.INTER_AREA)
    return torch.tensor(img).permute(2, 0, 1).unsqueeze(0).cuda()


def evaluate(model_paths, split: str = "test", half_res: bool = False , method: str = "ours"):
    full_dict = {}
    per_view_dict = {}
    full_dict_polytopeonly = {}
    per_view_dict_polytopeonly = {}
    print("")

    for scene_dir in model_paths:
        #try:
        print("Scene:", scene_dir)
        full_dict[scene_dir] = {}
        per_view_dict[scene_dir] = {}
        full_dict_polytopeonly[scene_dir] = {}
        per_view_dict_polytopeonly[scene_dir] = {}

        test_dir = Path(scene_dir) / split

        ext = "_halfres" if half_res else ""

        for method_name in os.listdir(test_dir):
            if not method_name.startswith(method):
                continue
            print("Method:", method_name)

            full_dict[scene_dir][method_name] = {}
            per_view_dict[scene_dir][method_name] = {}
            full_dict_polytopeonly[scene_dir][method_name] = {}
            per_view_dict_polytopeonly[scene_dir][method_name] = {}

            method_dir = test_dir / method_name
            gt_dir = method_dir / "gt"
            renders_dir = method_dir / "renders"
            renders, gts, image_names = readImages(renders_dir, gt_dir)

            if half_res:
                renders = [half_res_image(image) for image in renders]
                gts = [half_res_image(image) for image in gts]

            ssims = []
            psnrs = []
            lpipss = []

            for idx in tqdm(range(len(renders)), desc="Metric evaluation progress"):
                ssims.append(ssim(renders[idx], gts[idx]))
                psnrs.append(psnr(renders[idx], gts[idx]))
                lpipss.append(lpips_fn(renders[idx], gts[idx]).detach())

            def mae_psnr(psnrs):
                mae = 10 ** (-psnrs / 10)
                return -10 * torch.log10(mae.mean())

            print("  SSIM : {:>12.7f}".format(torch.tensor(ssims).mean(), ".5"))
            print("  PSNR : {:>12.7f}".format(torch.tensor(psnrs).mean(), ".5"))
            print("  MAEPSNR : {:>12.7f}".format(mae_psnr(torch.tensor(psnrs)), ".5"))
            print("  LPIPS: {:>12.7f}".format(torch.tensor(lpipss).mean(), ".5"))
            print("")

            full_dict[scene_dir][method_name].update({"SSIM": torch.tensor(ssims).mean().item(),
                                                    "PSNR": torch.tensor(psnrs).mean().item(),
                                                    "LPIPS": torch.tensor(lpipss).mean().item(),
                                                    "MAEPSNR": mae_psnr(torch.tensor(psnrs)).item()})
            per_view_dict[scene_dir][method_name].update(
                {"SSIM": {name: ssim for ssim, name in zip(torch.tensor(ssims).tolist(), image_names)},
                    "PSNR": {name: psnr for psnr, name in zip(torch.tensor(psnrs).tolist(), image_names)},
                    "LPIPS": {name: lp for lp, name in zip(torch.tensor(lpipss).tolist(), image_names)}})

        with open(scene_dir + f"/results_{method}_{split}{ext}.json", 'w') as fp:
            json.dump(full_dict[scene_dir], fp, indent=True)
        with open(scene_dir + f"/per_view_{method}_{split}{ext}.json", 'w') as fp:
            json.dump(per_view_dict[scene_dir], fp, indent=True)
        # except:
        #     print("Unable to compute metrics for model", scene_dir)


def evaluate_dir(renders_dir, gt_dir, half_res: bool = False):
    full_dict = {}
    per_view_dict = {}
    print("")
    renders_dir = Path(renders_dir)
    gt_dir = Path(gt_dir)
    renders, gts, image_names = readImages(renders_dir, gt_dir)

    if half_res:
        renders = [half_res_image(image) for image in renders]
        gts = [half_res_image(image) for image in gts]

    ssims = []
    psnrs = []
    lpipss = []

    for idx in tqdm(range(len(renders)), desc="Metric evaluation progress"):
        ssims.append(ssim(renders[idx], gts[idx]))
        psnrs.append(psnr(renders[idx], gts[idx]))
        lpipss.append(lpips_fn(renders[idx], gts[idx]).detach())

    def mae_psnr(psnrs):
        mae = 10 ** (-psnrs / 10)
        return -10 * torch.log10(mae.mean())

    print("  SSIM : {:>12.7f}".format(torch.tensor(ssims).mean(), ".5"))
    print("  PSNR : {:>12.7f}".format(torch.tensor(psnrs).mean(), ".5"))
    print("  MAEPSNR : {:>12.7f}".format(mae_psnr(torch.tensor(psnrs)), ".5"))
    print("  LPIPS: {:>12.7f}".format(torch.tensor(lpipss).mean(), ".5"))
    print("")

    full_dict.update({"SSIM": torch.tensor(ssims).mean().item(),
                      "PSNR": torch.tensor(psnrs).mean().item(),
                      "LPIPS": torch.tensor(lpipss).mean().item(),
                      "MAEPSNR": mae_psnr(torch.tensor(psnrs)).item()})
    per_view_dict.update(
        {"SSIM": {name: ssim for ssim, name in zip(torch.tensor(ssims).tolist(), image_names)},
         "PSNR": {name: psnr for psnr, name in zip(torch.tensor(psnrs).tolist(), image_names)},
         "LPIPS": {name: lp for lp, name in zip(torch.tensor(lpipss).tolist(), image_names)}})

    with open(f"results.json", 'w') as fp:
        json.dump(full_dict, fp, indent=True)
    with open(f"per_view.json", 'w') as fp:
        json.dump(per_view_dict, fp, indent=True)


# def evaluate_plt(dir , half_res: bool = False):
#     test_folder = os.path.join(dir, "test")
#     train_folder = os.path.join(dir, "train")
#     val_folder = os.path.join(dir, "val")
#     test_list = os.listdir(test_folder)
#     # 创建 plot
#     psnr_values = {"test": [], "train": [], "val": []}
#     for i, test_cur in enumerate(test_list):
        

#         test_render_dir = Path(test_folder) / test_cur  / "render"
#         test_gt_dir = Path(test_folder) / test_cur  / "gt"

#         train_render_dir = Path(train_folder) / test_cur /  "render"
#         train_gt_dir = Path(train_folder)  / test_cur /  "gt"

#         val_render_dir = Path(val_folder)  / test_cur /  "render"
#         val_gt_dir = Path(val_folder)  / test_cur /  "gt"
        
        
#         labels = ["test", "train", "val"]
#         for render_dir , gt_dir , label in zip([test_render_dir, train_render_dir, val_render_dir], 
#                                        [test_gt_dir, train_gt_dir, val_gt_dir],
#                                        ["test", "train", "val"]):
#             renders, gts, image_names = readImages(render_dir, gt_dir)

#             if half_res:
#                 renders = [half_res_image(image) for image in test_render_dir]
#                 gts = [half_res_image(image) for image in test_gt_dir]

#             ssims = []
#             psnrs = []
#             lpipss = []

#             for idx in tqdm(range(len(renders)), desc="Metric evaluation progress"):
#                 ssims.append(ssim(renders[idx], gts[idx]))
#                 psnrs.append(psnr(renders[idx], gts[idx]))
#                 lpipss.append(lpips_fn(renders[idx], gts[idx]).detach())

#             def mae_psnr(psnrs):
#                 mae = 10 ** (-psnrs / 10)
#                 return -10 * torch.log10(mae.mean())
#             mean_psnr = torch.tensor(psnrs).mean().item()
#             # 在plot 上画出该点，横坐标为 i ，纵坐标为 mean_psnr
#             psnr_values[label].append(mean_psnr)
#     x_values = list(range(len(test_list)))

#     # Plotting the PSNR values
#     plt.figure(figsize=(10, 6))
#     plt.plot(x_values, psnr_values["test"], label="Test PSNR", marker='o')
#     plt.plot(x_values, psnr_values["train"], label="Train PSNR", marker='o')
#     plt.plot(x_values, psnr_values["val"], label="Val PSNR", marker='o')

#     plt.xlabel("Dataset")
#     plt.ylabel("Mean PSNR")
#     plt.title("PSNR Values for Test, Train, and Val")
#     #plt.xticks(x_values, labels)
#     plt.legend()
#     plt.grid(True)
#     plt.savefig("PSNR_values.png")
#     plt.show()
    
#     return
def evaluate_plt(dir, half_res: bool = False):
    test_folder = os.path.join(dir, "test")
    train_folder = os.path.join(dir, "train")
    val_folder = os.path.join(dir, "val")
    test_list = os.listdir(test_folder)
    
    # 创建 PSNR 字典
    psnr_values = {"test": [], "train": [], "val": []}
    
    for i, test_cur in enumerate(test_list):
        test_render_dir = Path(test_folder) / test_cur / "render"
        test_gt_dir = Path(test_folder) / test_cur / "gt"
        train_render_dir = Path(train_folder) / test_cur / "render"
        train_gt_dir = Path(train_folder) / test_cur / "gt"
        val_render_dir = Path(val_folder) / test_cur / "render"
        val_gt_dir = Path(val_folder) / test_cur / "gt"
        
        labels = ["test", "train", "val"]
        for render_dir, gt_dir, label in zip([test_render_dir, train_render_dir, val_render_dir], 
                                             [test_gt_dir, train_gt_dir, val_gt_dir],
                                             ["test", "train", "val"]):
            renders, gts, image_names = readImages(render_dir, gt_dir)

            if half_res:
                renders = [half_res_image(image) for image in renders]
                gts = [half_res_image(image) for image in gts]

            psnrs = []

            for idx in tqdm(range(len(renders)), desc="Metric evaluation progress"):
                psnrs.append(psnr(renders[idx], gts[idx]))

            mean_psnr = torch.tensor(psnrs).mean().item()
            psnr_values[label].append(mean_psnr)
    
    # 保存 PSNR 字典为 JSON 文件
    with open("psnr_values.json", "w") as json_file:
        json.dump(psnr_values, json_file, indent=4)
    
    x_values = list(range(len(test_list)))

    # 计算各自的平均值
    mean_test_psnr = sum(psnr_values["test"]) / len(psnr_values["test"])
    mean_train_psnr = sum(psnr_values["train"]) / len(psnr_values["train"])
    mean_val_psnr = sum(psnr_values["val"]) / len(psnr_values["val"])

    # Plotting the PSNR values
    plt.figure(figsize=(10, 6))
    plt.plot(x_values, psnr_values["test"], label="Test PSNR", marker='o')
    plt.plot(x_values, psnr_values["train"], label="Train PSNR", marker='o')
    plt.plot(x_values, psnr_values["val"], label="Val PSNR", marker='o')

    # 标注平均值
    plt.axhline(y=mean_test_psnr, color='r', linestyle='--', label=f"Mean Test PSNR: {mean_test_psnr:.2f}")
    plt.axhline(y=mean_train_psnr, color='g', linestyle='--', label=f"Mean Train PSNR: {mean_train_psnr:.2f}")
    plt.axhline(y=mean_val_psnr, color='b', linestyle='--', label=f"Mean Val PSNR: {mean_val_psnr:.2f}")

    plt.xlabel("Dataset")
    plt.ylabel("Mean PSNR")
    plt.title("PSNR Values for Test, Train, and Val")
    plt.legend()
    plt.grid(True)
    plt.savefig("PSNR_values.png")
   # plt.show()
#    plt.savefig("PSNR_values.png")
    return
if __name__ == "__main__":
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    lpips_fn = lpips.LPIPS(net='vgg').to(device)

    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    parser.add_argument('--model_paths', '-m', nargs="+", type=str, default=[])
    parser.add_argument('--split', '-s', type=str, default="test")
    parser.add_argument('--half_res', action="store_true")
    parser.add_argument("--method", type=str, default="ours", help="Method prefix to filter directories")
    parser.add_argument('--render_dir', type=str, default="")
    parser.add_argument('--gt_dir', type=str, default="")
    args = parser.parse_args()
    evaluate_plt('output\increment\pen1\increment')
    
