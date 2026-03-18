import torch
import torch.nn as nn
from scene import Scene, DeformModel
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from utils.pose_utils import pose_spherical, render_wander_path
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
import imageio
import numpy as np
from fast_pytorch_kmeans import KMeans
import open3d as o3d
from utils.point_visual_util import build_pointcloud_segm
import einops
from einops.layers.torch import Rearrange
from torch_scatter import scatter_mean, scatter_std
from sklearn.cluster import DBSCAN


def quaternion_multiply(q1, q2):
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return torch.stack((w, x, y, z), dim=-1)


def cluster_gaussians(dataset: ModelParams, iteration: int, n_keys=512, visualization=True, max_time=0.5):
    model_path = dataset.model_path
    data_type, name = model_path.split('/')[-2:]
    # save_path = f'./figures/points_exactK/{data_type}/{name}'

    # makedirs(save_path, exist_ok=True)

    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        deform = DeformModel(dataset.is_blender, dataset.is_6dof, dataset.max_time)
        deform.load_weights(dataset.model_path)

        aabb = torch.tensor([[-3., -3., 0.], [3., 3., 6.]], device='cuda')

        xyz = gaussians.get_xyz
        deform_code = deform.code_field(xyz)
        deform_seg = deform.code_field.seg(deform_code)
        opacity = gaussians.get_opacity

        dxyz = deform.deform.get_translation(xyz, torch.zeros((len(deform_code), 1), device='cuda'), deform_code)

        # static mask
        sampled_time = torch.arange(0, int(100 * max_time), 1, device='cuda') / 100
        sampled_time = einops.repeat(sampled_time, 't -> n_points t', n_points=xyz.shape[0])
        static_mask = torch.ones_like(sampled_time[:, 0], dtype=torch.bool)
        for i in range(int(100 * max_time)):
            dxyz_t = deform.deform.get_translation(xyz, sampled_time[:, i:i + 1], deform_code)
            static_mask &= ((dxyz_t - dxyz).norm(dim=1) < 0.01)
        motion_mask = ~static_mask

        def nmlz(x):
            return x / x.norm(dim=-1, keepdim=True)

        feature = torch.cat([deform_seg], dim=-1) * motion_mask.unsqueeze(-1)

        kmeans = KMeans(n_clusters=n_keys, mode='euclidean', verbose=1)
        labels = kmeans.fit_predict(feature)

        key_xyz = scatter_mean(xyz, labels, dim=0)
        key_feature = scatter_mean(feature, labels, dim=0)
        key_feature_std = scatter_std(feature, labels, dim=0)
        # print(key_feature, key_feature_std)

        # clustering = DBSCAN(eps=0.1, min_samples=2).fit_predict(einops.asnumpy(key_feature))
        # labels = torch.tensor(clustering.labels_, device='cuda')


        # visualization
        for i in [0, 20, 40, 59]:
            t = torch.ones_like(xyz[..., :1]) * i / 60
            d_xyz = torch.zeros_like(gaussians.get_xyz)
            d_rotation = torch.zeros_like(gaussians.get_rotation)
            d_scaling = torch.zeros_like(gaussians.get_scaling)

            d_xyz[motion_mask], d_rotation[motion_mask], d_scaling[motion_mask] = deform.step_full_rot(
                xyz[motion_mask], t[motion_mask], deform_code[motion_mask]
            )
            if static_mask.sum() > 0:
                d_xyz[static_mask], d_rotation[static_mask], d_scaling[static_mask] = deform.step_full_rot(
                    xyz[static_mask], t[static_mask] * 0., deform_code[static_mask]
                )

            points = einops.asnumpy(xyz + d_xyz)
            pcds = o3d.geometry.PointCloud()
            pcds = pcds + build_pointcloud_segm(points, einops.asnumpy(labels))
            # o3d.io.write_point_cloud(f"{save_path}/segmentations_{i:03d}.ply", pcds, write_ascii=True)
            # with open(f"{save_path}/static_mask.npy", 'wb') as f:
            #     np.save(f, einops.asnumpy(static_mask))

        if visualization:
            o3d.visualization.draw_geometries([pcds])

            points = einops.asnumpy((xyz + dxyz)[static_mask])
            pcds = o3d.geometry.PointCloud()
            pcds = pcds + build_pointcloud_segm(points, einops.asnumpy(labels[static_mask]))
            o3d.visualization.draw_geometries([pcds])
            #
            points = einops.asnumpy((xyz + dxyz)[~static_mask])
            pcds = o3d.geometry.PointCloud()
            pcds = pcds + build_pointcloud_segm(points, einops.asnumpy(labels[~static_mask]))
            o3d.visualization.draw_geometries([pcds])


        return {'labels': labels, 'key_xyz': key_xyz}, (gaussians, scene, deform)


if __name__ == '__main__':
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--vis", action="store_true")
    parser.add_argument("--K", default=512, type=int)
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    ret_dict, model_state = cluster_gaussians(model.extract(args), args.iteration, n_keys=args.K, visualization=args.vis, max_time=args.max_time)

