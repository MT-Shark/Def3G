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

import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from utils.rigid_utils import from_homogenous, to_homogenous


def quaternion_multiply(q1, q2):
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return torch.stack((w, x, y, z), dim=-1)


def render(viewpoint_camera, pc: GaussianModel, pipe, bg_color: torch.Tensor, d_xyz, d_rotation, d_scaling, is_6dof=False,
           scaling_modifier=1.0, override_color=None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    if is_6dof:
        if torch.is_tensor(d_xyz) is False:
            means3D = pc.get_xyz
        else:
            means3D = from_homogenous(
                torch.bmm(d_xyz, to_homogenous(pc.get_xyz).unsqueeze(-1)).squeeze(-1))
    else:
        means3D = pc.get_xyz + d_xyz
    
    # 确保 means3D 连续且在正确设备上
    means3D = means3D.contiguous()
    
    means2D = screenspace_points
    opacity = pc.get_opacity

    # filter out invisible Gaussians
    valid = pc.filter_gaussians(viewpoint_camera, xyz=means3D.detach())

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)[valid]
    else:
        if isinstance(d_scaling, float):
            scales = pc.get_scaling
        else:
            scales = pc.modify_scaling(d_scaling)
        
        if isinstance(d_rotation, float):
            rotations = pc.get_rotation
        else:
            rotations = quaternion_multiply(pc.get_rotation, d_rotation)

    # 确保 scales 和 rotations 连续
    if scales is not None:
        scales = scales.contiguous()
    if rotations is not None:
        rotations = rotations.contiguous()

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if colors_precomp is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)[valid]
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    # 确保所有输入张量都是连续的且在 CUDA 上
    means3D_valid = means3D[valid].contiguous()
    means2D_valid = means2D[valid].contiguous()
    opacity_valid = opacity[valid].contiguous()
    
    if shs is not None:
        shs_valid = shs[valid].contiguous()
    else:
        shs_valid = None
    
    if colors_precomp is not None:
        colors_precomp = colors_precomp.contiguous()
    
    if scales is not None:
        scales_valid = scales[valid].contiguous()
    else:
        scales_valid = None
    
    if rotations is not None:
        rotations_valid = rotations[valid].contiguous()
    else:
        rotations_valid = None

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    rendered_image, radii, depth = rasterizer(
        means3D=means3D_valid,
        means2D=means2D_valid,
        shs=shs_valid,
        colors_precomp=colors_precomp,
        opacities=opacity_valid,
        scales=scales_valid,
        rotations=rotations_valid,
        cov3D_precomp=cov3D_precomp)

    # 修复：使用 radii 之前进行类型检查和设备检查
    visibility_filter = torch.zeros_like(valid, dtype=torch.bool, device="cuda")
    radii_full = torch.zeros_like(valid, dtype=torch.int, device="cuda")
    
    # 确保 radii 在正确设备上且类型正确
    if radii is not None and radii.numel() > 0:
        radii = radii.to(device="cuda", dtype=torch.int)
        visibility_filter[valid] = radii > 0
        radii_full[valid] = radii
    else:
        visibility_filter[valid] = False

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter": visibility_filter,
            'depth_filter': valid,
            "radii": radii_full,
            "depth": depth}


def render_detach(viewpoint_camera, pc: GaussianModel, pipe, bg_color: torch.Tensor, d_xyz, d_rotation, d_scaling,
           is_6dof=False,
           scaling_modifier=1.0, override_color=None):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    if is_6dof:
        if torch.is_tensor(d_xyz) is False:
            means3D = pc.get_xyz.detach()
        else:
            means3D = from_homogenous(
                torch.bmm(d_xyz, to_homogenous(pc.get_xyz).unsqueeze(-1)).squeeze(-1))
    else:
        means3D = pc.get_xyz.detach() + d_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity.detach()

    # filter out invisible Gaussians
    valid = pc.filter_gaussians(viewpoint_camera, xyz=means3D.detach())

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)[valid]
    else:
        if isinstance(d_scaling, float):
            scales = pc.get_scaling.detach()
        else:
            scales = pc.modify_scaling(d_scaling).detach()
            # scales = pc.get_scaling + d_scaling
        # rotations = pc.get_rotation + d_rotation
        if isinstance(d_rotation, float):
            rotations = pc.get_rotation.detach()
        else:
            rotations = quaternion_multiply(pc.get_rotation, d_rotation).detach()

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if colors_precomp is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)[valid].detach()
        else:
            shs = pc.get_features.detach()
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    rendered_image, radii, depth = rasterizer(
        means3D=means3D[valid],
        means2D=means2D[valid],
        shs=shs[valid],
        colors_precomp=colors_precomp,
        opacities=opacity[valid],
        scales=scales[valid],
        rotations=rotations[valid],
        cov3D_precomp=cov3D_precomp)

    visibility_filter = torch.zeros_like(valid, dtype=torch.bool, device="cuda")
    visibility_filter[valid] = radii > 0
    radii_full = torch.zeros_like(valid, dtype=torch.int, device="cuda")
    radii_full[valid] = radii

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter": visibility_filter,
            'depth_filter': valid,
            "radii": radii_full,
            "depth": depth}
