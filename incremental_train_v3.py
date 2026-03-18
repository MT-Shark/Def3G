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

import os
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim, kl_divergence
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel, DeformModel_incremental
from utils.general_utils import safe_state, get_linear_noise_func,quaternion_multiply
import uuid
import einops
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
import random
from itertools import groupby
import torchvision
try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def training(dataset, opt, pipe, testing_iterations, saving_iterations, n_keys, vel_start_time=0.0):
    tb_writer = prepare_output_and_logger(dataset)
    # gaussians = GaussianModel(dataset.sh_degree)
    # deform = DeformModel_incremental(dataset.is_blender, dataset.is_6dof, max_incremental_time=dataset.max_time, max_warm_up_time=args.incremental_warmup_time , vel_start_time=vel_start_time)
    # deform.train_setting(opt)

    # scene = Scene(dataset, gaussians)
    # gaussians.training_setup(opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    best_psnr = 0.0
    best_iteration = 0
    incremental_warmup_time = args.incremental_warmup_time
    incremental_max_time = args.incremental_max_time
    incremental_warmup_iterations = args.incremental_warmup_iterations
    deform_max_time = args.deform_max_time
    progress_bar = tqdm(range(incremental_warmup_iterations), desc="Training progress")
    smooth_term = get_linear_noise_func(lr_init=0.1, lr_final=1e-15, lr_delay_mult=0.01, max_steps=20000)
    if not args.skip_warmup:
        gaussians = GaussianModel(dataset.sh_degree)
        deform = DeformModel_incremental(dataset.is_blender, dataset.is_6dof, max_incremental_time=dataset.max_time, 
                             max_warm_up_time=args.incremental_warmup_time , vel_start_time=vel_start_time , deform_max_time=args.deform_max_time)
        deform.train_setting(opt)
        scene = Scene(dataset, gaussians)
        gaussians.training_setup(opt)
        for iteration in range(1, incremental_warmup_iterations + 1):
            if network_gui.conn == None:
                network_gui.try_connect()
            while network_gui.conn != None:
                try:
                    net_image_bytes = None
                    custom_cam, do_training, pipe.do_shs_python, pipe.do_cov_python, keep_alive, scaling_modifer = network_gui.receive()
                    if custom_cam != None:
                        net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                        net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2,
                                                                                                                0).contiguous().cpu().numpy())
                    network_gui.send(net_image_bytes, dataset.source_path)
                    if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                        break
                except Exception as e:
                    network_gui.conn = None

            iter_start.record()

            # Every 1000 its we increase the levels of SH up to a maximum degree
            if iteration % 1000 == 0:
                gaussians.oneupSHdegree()

            # Pick a random Camera
            if not viewpoint_stack or iteration == opt.warm_up:
                if iteration < opt.warm_up:
                    viewpoint_stack = scene.getInitCameras().copy()
                else:
                    viewpoint_stack = scene.getTrainCameras().copy()
                    if opt.gradual:
                        # cur_max_fid = ((iteration - opt.warm_up) // 1000 + 1.) / ((10000 - opt.warm_up) // 1000 + 1.) * 0.75
                        # cur_max_fid = min(cur_max_fid, 0.75)
                        cur_max_fid = ((iteration - opt.warm_up) // 1000 + 1.) / ((10000 - opt.warm_up) // 1000 + 1.) * incremental_warmup_time
                        cur_max_fid = min(cur_max_fid, incremental_warmup_time)
                        viewpoint_stack = [viewpoint for viewpoint in viewpoint_stack if viewpoint.fid <= cur_max_fid]

            total_frame = len(viewpoint_stack)
            time_interval = 1 / total_frame

            viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
            if dataset.load2gpu_on_the_fly:
                viewpoint_cam.load2device()
            fid = viewpoint_cam.fid

            if iteration < opt.warm_up:
                d_xyz, d_rotation, d_scaling = 0.0, 0.0, 0.0
            else:
                N = gaussians.get_xyz.shape[0]
                time_input = fid.unsqueeze(0).expand(N, -1)
                ast_noise = 0 if dataset.is_blender else torch.randn(1, 1, device='cuda').expand(N, -1) * time_interval * smooth_term(iteration)
                deform_code = gaussians.get_deform_code
                d_xyz, d_rotation, d_scaling = deform.step(gaussians.get_xyz.detach(), time_input + ast_noise,
                                                                deform_code)

            # Render
            render_pkg_re = render(viewpoint_cam, gaussians, pipe, background, d_xyz, d_rotation, d_scaling, dataset.is_6dof)
            image, viewspace_point_tensor, visibility_filter, radii, depth_filter = render_pkg_re["render"], render_pkg_re[
                "viewspace_points"], render_pkg_re["visibility_filter"], render_pkg_re["radii"], render_pkg_re[
                "depth_filter"]
            # depth = render_pkg_re["depth"]

            # Loss
            gt_image = viewpoint_cam.original_image.cuda()
            Ll1 = l1_loss(image, gt_image)
            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))

            # anisotropy reg
            # scale_ratio = torch.max(gaussians.get_scaling, dim=-1).values / torch.min(gaussians.get_scaling, dim=-1).values
            # ani_reg = torch.relu(scale_ratio - 5.).mean()
            # loss = loss + 1.0 * ani_reg

            # mask reg
            # if iteration > opt.warm_up:
            #     motion_seg = deform.code_field.seg(deform_code)
            #     seg_loss = torch.mean(motion_seg * (1 - motion_seg) / (motion_seg ** 2 + (1 - motion_seg) ** 2))
            #     loss = loss + 0.01 * seg_loss

            

            loss.backward()

            iter_end.record()

            if dataset.load2gpu_on_the_fly:
                viewpoint_cam.load2device('cpu')

            with torch.no_grad():
                # Progress bar
                ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
                if iteration % 10 == 0:
                    progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                    progress_bar.update(10)
                if iteration == opt.iterations:
                    progress_bar.close()

                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter],
                                                                    radii[visibility_filter])

                # Log and save
                cur_psnr = training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end),
                                        testing_iterations, scene, render, (pipe, background), deform,
                                        dataset.load2gpu_on_the_fly, dataset.is_6dof)
                if iteration in testing_iterations:
                    if cur_psnr.item() > best_psnr:
                        best_psnr = cur_psnr.item()
                        best_iteration = iteration

                if iteration in saving_iterations:
                    print("\n[ITER {}] Saving Gaussians".format(iteration))
                    scene.save(iteration)
                    deform.save_weights(args.model_path, iteration)

                # Densification
                if iteration < opt.densify_until_iter:
                    # Keep track of max radii in image-space for pruning
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter],
                                                                        radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                    if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                        size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                        gaussians.densify_and_prune(opt.densify_grad_threshold, 0.08, scene.cameras_extent,
                                                    size_threshold)
                        # gaussians.compute_3D_filter(cameras=scene.getTrainCameras().copy())

                    if iteration % opt.opacity_reset_interval == 0 or (
                            dataset.white_background and iteration == opt.densify_from_iter):
                        gaussians.reset_opacity()

                # Optimizer step
                if iteration < opt.iterations:
                    gaussians.optimizer.step()
                    gaussians.update_learning_rate(iteration)
                    deform.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none=True)
                    deform.optimizer.zero_grad()
                    deform.update_learning_rate(iteration)
    else:
        iteration = incremental_warmup_iterations
        gaussians = GaussianModel(dataset.sh_degree)
        deform = DeformModel_incremental(dataset.is_blender, dataset.is_6dof, max_incremental_time=dataset.max_time, 
                             max_warm_up_time=args.incremental_warmup_time , vel_start_time=vel_start_time , deform_max_time=args.deform_max_time)
        deform.train_setting(opt)

        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        gaussians.training_setup(opt)
        deform.load_weights(args.model_path, iteration)
        
    #print("Best PSNR = {} in Iteration {}".format(best_psnr, best_iteration))
    '''Start Incremental Training!'''

    '''获得 static & motion mask 以及组合系数'''
    with torch.no_grad():
        xyz = gaussians.get_xyz
        deform_code = gaussians.get_deform_code
        #deform_code = deform.code_field(xyz)
        # gate = deform.deform.get_gate(deform_code)
        static_threshold=0.01
        dxyz, _, _ = deform.step(xyz, torch.zeros((len(deform_code), 1), device='cuda'), deform_code , deform_max_time= deform_max_time)
        sampled_time = torch.arange(0, incremental_warmup_time, 0.01, device='cuda') 
        sampled_time = einops.repeat(sampled_time, 't -> n_points t', n_points=xyz.shape[0])
        static_mask = torch.ones_like(sampled_time[:, 0], dtype=torch.bool)
        for i in range(sampled_time.shape[-1]):
            dxyz_t, _, _ = deform.step(xyz, sampled_time[:, i:i + 1], deform_code, deform_max_time= deform_max_time)
            static_mask &= ((dxyz_t - dxyz).norm(dim=1) < static_threshold)
        motion_mask = ~static_mask
        #deform_seg = deform.code_field.seg(deform_code)
        
    with torch.no_grad():
        d_xyz = torch.zeros_like(gaussians.get_xyz)
        d_rot= torch.zeros_like(gaussians.get_rotation)
        d_scaling = torch.zeros_like(gaussians.get_scaling)
        t0 = torch.zeros_like(xyz[..., :1])
        d_xyz[static_mask], d_rot[static_mask], d_scaling[static_mask] = deform.step(
            xyz[static_mask], t0[static_mask], deform_code[static_mask],deform_max_time= deform_max_time
        )

        t_max = torch.tensor([deform.max_warm_up_time],device='cuda').unsqueeze(0).expand(xyz.shape[0], -1)
        d_xyz[motion_mask], d_rot[motion_mask], d_scaling[motion_mask] = deform.step(
                xyz[motion_mask], t_max[motion_mask], deform_code[motion_mask],deform_max_time= deform_max_time
            )

    

    ''' 获得增量时刻的训练相机位姿'''
    train_views = scene.getTrainCameras()
    val_views = scene.getValCameras()
    test_views = scene.getTestCameras()
    views , val_views, test_views = reassign_train_val_test(train_views,val_views, test_views, train_max_time=incremental_max_time)
    
    
    filtered_views = [view for view in views if view.fid > incremental_warmup_time and view.fid <= incremental_max_time]
    sorted_list = sorted(filtered_views, key=lambda x: x.fid)
    incremental_views_group = [list(v) for k, v in groupby(sorted_list , key=lambda x: x.fid)]# 所有views 根据time stamp 分组
    opt_iter = 20 # 每一次优化次数
    dt = 1/88
    render_path = os.path.join(args.model_path,"increment")
    os.makedirs(os.path.join(render_path, "test"), exist_ok=True)
    os.makedirs(os.path.join(render_path, "train"), exist_ok=True)
    os.makedirs(os.path.join(render_path, "val"), exist_ok=True)
    # 获得val 相机位姿
    
    filtered_val_views = [view for view in val_views if view.fid > incremental_warmup_time and view.fid <= incremental_max_time]
    sorted_val_list = sorted(filtered_val_views, key=lambda x: x.fid)
    incremental_val_views_group = [list(v) for k, v in groupby(sorted_val_list , key=lambda x: x.fid)]# 所有views 根据time stamp 分组

    # 获得 test 相机位姿
    
    sorted_test_list = sorted(test_views, key=lambda x: x.fid)
    incremental_test_views_group = [list(v) for k, v in groupby(sorted_test_list , key=lambda x: x.fid)]# 所有views 根据time stamp 分组

    ''' 遍历所有时刻 '''

    # deform.increment_init(torch.tensor([incremental_warmup_time],device='cuda'))
    deform.train_setting(opt)
    gaussians.training_setup(opt)

    print('Incremental Training Starts!')
    for idx, view_group in enumerate(tqdm(incremental_views_group, desc="Rendering progress")):
        # 读入 当前时刻所有相机视角
        # 初始化可学习的参数，optimizer
        # deform.optimize_init(opt)
        for i in range(opt_iter):# 进入优化循环
            # 从view_group随机抽取一个相机视角
            view = random.choice(view_group)
            view.load2device()
            d_xyz = torch.zeros_like(gaussians.get_xyz)
            d_rot= torch.zeros_like(gaussians.get_rotation)
            d_scaling = torch.zeros_like(gaussians.get_scaling)
            t0 = torch.zeros_like(xyz[..., :1])
            d_xyz[static_mask], d_rot[static_mask], d_scaling[static_mask] = deform.step(
                xyz[static_mask], t0[static_mask], deform_code[static_mask],deform_max_time= deform_max_time
            )
            # 调用deform_incremental内的函数，得到 d_xyz, d_rot, d_scale
            deform_code = gaussians.get_deform_code
            d_xyz[motion_mask], d_rot[motion_mask] , d_scaling[motion_mask]= deform.step(
                gaussians.get_xyz[motion_mask].detach() ,
                time_emb=view.fid.expand(xyz[motion_mask].shape[0], 1),
                deform_code=deform_code[motion_mask].detach(),
                dt=1/88
            )
            # Render
            render_pkg_re = render(view, gaussians, pipe, background, d_xyz, d_rot, d_scaling, dataset.is_6dof)
            image, viewspace_point_tensor, visibility_filter, radii, depth_filter = render_pkg_re["render"], render_pkg_re[
                "viewspace_points"], render_pkg_re["visibility_filter"], render_pkg_re["radii"], render_pkg_re[
                "depth_filter"]

            # 计算loss
            gt_image = view.original_image.cuda()
            Ll1 = l1_loss(image, gt_image)
            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))

            # backward
            loss.backward(retain_graph=True)
            # update
            deform.optimizer.step()
            deform.optimizer.zero_grad()
            gaussians.optimizer.zero_grad(set_to_none=True)
            # can include gs into optimization

        '''额外对gaussian 优化'''
        for i in range(100):
            view = random.choice(view_group)
            view.load2device()
            # Render
            render_pkg_re = render(view, gaussians, pipe, background, d_xyz.detach(), d_rot.detach(), d_scaling.detach(), dataset.is_6dof)
            image = render_pkg_re["render"]
            # 计算loss
            gt_image = view.original_image.cuda()
            Ll1 = l1_loss(image, gt_image)
            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))

            # backward
            loss.backward()
            # update
            gaussians.optimizer.step()
            gaussians.update_learning_rate(iteration)
            gaussians.optimizer.zero_grad(set_to_none=True)
            deform.optimizer.zero_grad()
        '''end'''

        # 更新 weights
        # deform.update_weights(view.fid.item())
        # deform.update_deformation(d_xyz_total[motion_mask], d_rot_total[motion_mask] , d_scaling[motion_mask] , view.fid.item() )
        # deform.update_masks(static_mask=static_mask, motion_mask=motion_mask)
        # 渲染 刚刚这些视角的图片 以及validation视角的图片
        os.makedirs(os.path.join(render_path, "test", "{0:04}".format(idx)), exist_ok=True)
        test_render = os.path.join(render_path, "test", "{0:04}".format(idx) , "render")
        test_gt = os.path.join(render_path, "test", "{0:04}".format(idx) , "gt")
        os.makedirs(test_render, exist_ok=True)
        os.makedirs(test_gt, exist_ok=True)

        os.makedirs(os.path.join(render_path, "train", "{0:04}".format(idx)), exist_ok=True)
        train_render = os.path.join(render_path, "train", "{0:04}".format(idx) , "render")
        train_gt = os.path.join(render_path, "train", "{0:04}".format(idx) , "gt")
        os.makedirs(train_render, exist_ok=True)
        os.makedirs(train_gt, exist_ok=True)

        os.makedirs(os.path.join(render_path, "val", "{0:04}".format(idx)), exist_ok=True)
        val_render = os.path.join(render_path, "val", "{0:04}".format(idx) , "render")
        val_gt = os.path.join(render_path, "val", "{0:04}".format(idx) , "gt")
        os.makedirs(val_render, exist_ok=True)
        os.makedirs(val_gt, exist_ok=True)
        with torch.no_grad():
            for view in view_group: # 训练视角
                view.load2device()
                render_pkg_re = render(view, gaussians, pipe, background, d_xyz, d_rot, d_scaling, dataset.is_6dof)
                image = render_pkg_re["render"]
                torchvision.utils.save_image(image, os.path.join(train_render, view.image_name + ".png"))
                torchvision.utils.save_image(view.original_image, os.path.join(train_gt, view.image_name + ".png"))

            for view in incremental_val_views_group[idx]: # val视角
                view.load2device()
                render_pkg_re = render(view, gaussians, pipe, background, d_xyz, d_rot, d_scaling, dataset.is_6dof)
                image = render_pkg_re["render"]
                torchvision.utils.save_image(image, os.path.join(val_render, view.image_name + ".png"))
                torchvision.utils.save_image(view.original_image, os.path.join(val_gt, view.image_name + ".png"))

            # 渲染增量的test 视角
            length_train = len(incremental_views_group)
            length_test = len(incremental_test_views_group)
            test_num = 10
            idx1 = min(length_train, idx + test_num + 1) 
            idx2 = min(max(0, idx + test_num -length_train + 1 ) , length_test )

            os.makedirs(args.model_path, exist_ok=True)
            count  = 0

              
            for j in range(idx + 1, idx1):
                '''基于现在的weights 以及 xyz deform'''
                fid_tmp = incremental_views_group[j][0].fid.cuda()
                d_xyz = torch.zeros_like(gaussians.get_xyz)
                d_rot= torch.zeros_like(gaussians.get_rotation)
                d_scaling = torch.zeros_like(gaussians.get_scaling)
                t0 = torch.zeros_like(xyz[..., :1])
                d_xyz[static_mask], d_rot[static_mask], d_scaling[static_mask] = deform.step(
                    xyz[static_mask], t0[static_mask], deform_code[static_mask],deform_max_time= deform_max_time
                )
                # 调用deform_incremental内的函数，得到 d_xyz, d_rot, d_scale
                deform_code = gaussians.get_deform_code
                d_xyz[motion_mask], d_rot[motion_mask] , d_scaling[motion_mask]= deform.step(
                    gaussians.get_xyz[motion_mask].detach() ,
                    time_emb=fid_tmp.expand(xyz[motion_mask].shape[0], 1),
                    deform_code=deform_code[motion_mask].detach(),
                    dt=1/88
                )

                for view in incremental_views_group[j]:
                    
                    view.load2device()
                    render_pkg_re = render(view, gaussians, pipe, background, d_xyz, d_rot, d_scaling, dataset.is_6dof)
                    image = render_pkg_re["render"]
                    torchvision.utils.save_image(image, os.path.join(test_render, "{0:04}.png".format(count)))
                    torchvision.utils.save_image(view.original_image, os.path.join(test_gt,"{0:04}.png".format(count)))
                    count += 1
                for view in incremental_val_views_group[j]:
                    view.load2device()
                    render_pkg_re = render(view, gaussians, pipe, background, d_xyz, d_rot, d_scaling, dataset.is_6dof)
                    image = render_pkg_re["render"]
                    torchvision.utils.save_image(image, os.path.join(test_render,"{0:04}.png".format(count)))
                    torchvision.utils.save_image(view.original_image, os.path.join(test_gt,"{0:04}.png".format(count)))
                    count += 1
                pass
            
            for j in range(0, idx2):
                '''基于现在的weights 以及 xyz deform'''
                fid_tmp = incremental_test_views_group[j][0].fid.cuda()
                d_xyz = torch.zeros_like(gaussians.get_xyz)
                d_rot= torch.zeros_like(gaussians.get_rotation)
                d_scaling = torch.zeros_like(gaussians.get_scaling)
                t0 = torch.zeros_like(xyz[..., :1])
                d_xyz[static_mask], d_rot[static_mask], d_scaling[static_mask] = deform.step(
                    xyz[static_mask], t0[static_mask], deform_code[static_mask],deform_max_time= deform_max_time
                )
                # 调用deform_incremental内的函数，得到 d_xyz, d_rot, d_scale
                deform_code = gaussians.get_deform_code
                d_xyz[motion_mask], d_rot[motion_mask] , d_scaling[motion_mask]= deform.step(
                    gaussians.get_xyz[motion_mask].detach() ,
                    time_emb=fid_tmp.expand(xyz[motion_mask].shape[0], 1),
                    deform_code=deform_code[motion_mask].detach(),
                    dt=1/88
                )
                for view in incremental_test_views_group[j]:
                    view.load2device()
                    render_pkg_re = render(view, gaussians, pipe, background, d_xyz, d_rot, d_scaling, dataset.is_6dof)
                    image = render_pkg_re["render"]
                    torchvision.utils.save_image(image, os.path.join(test_render,"{0:04}.png".format(count)))
                    torchvision.utils.save_image(view.original_image, os.path.join(test_gt,"{0:04}.png".format(count)))
                    count += 1
                pass
     
    print('Incremental Training Completes!')
    
    # 保存增量的权重
    
    # deform.save_incremental_weights(args.model_path, iteration)
    # deform.save_incremental_deformation(args.model_path, iteration)
    # deform.save_incremental_masks(args.model_path, iteration)
    
    '''continue rendering test views'''
    test_views = scene.getTestCameras()
    sorted_test_list = sorted(test_views, key=lambda x: x.fid)
    test_views_group = [list(v) for k, v in groupby(sorted_test_list , key=lambda x: x.fid)]# 所有views 根据time stamp 分组

    with torch.no_grad():
        cur_weights = next_weights = deform.weights_list[-1].detach()
        for idx, view_group in enumerate(tqdm(test_views_group, desc="Rendering progress")):
            d_xyz[motion_mask], d_rot[motion_mask] , d_scaling[motion_mask] = deform.step(xyz[motion_mask].detach() + d_xyz[motion_mask].detach(),
                                                                                            deform_code[motion_mask].detach() , cur_weights, next_weights , dt = 1/88)
            
            for view in view_group:
                view.load2device()
                fid = view.fid
                # Render
                render_pkg_re = render(view, gaussians, pipe, background, d_xyz, d_rot, d_scaling, dataset.is_6dof)
                rendering = render_pkg_re["render"]
                torchvision.utils.save_image(rendering, os.path.join(render_path, 'test',view.image_name + ".png"))
                

def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str = os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene: Scene, renderFunc,
                    renderArgs, deform, load2gpu_on_the_fly, is_6dof=False):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    test_psnr = 0.0
    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras()},
                              {'name': 'train',
                               'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in
                                           range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                # images = torch.tensor([], device="cuda")
                # gts = torch.tensor([], device="cuda")
                images = []
                gts = []
                for idx, viewpoint in enumerate(config['cameras']):
                    if load2gpu_on_the_fly:
                        viewpoint.load2device()
                    fid = viewpoint.fid
                    xyz = scene.gaussians.get_xyz
                    deform_code = scene.gaussians.get_deform_code
                    # deform_code = deform.code_field(xyz)
                    time_input = fid.unsqueeze(0).expand(xyz.shape[0], -1)
                    d_xyz, d_rotation, d_scaling = deform.step(xyz.detach(), time_input, deform_code)
                    image = torch.clamp(
                        renderFunc(viewpoint, scene.gaussians, *renderArgs, d_xyz, d_rotation, d_scaling, is_6dof)["render"],
                        0.0, 1.0).cpu()
                    gt_image = torch.clamp(viewpoint.original_image.cpu(), 0.0, 1.0)
                    # images = torch.cat((images, image.unsqueeze(0)), dim=0)
                    # gts = torch.cat((gts, gt_image.unsqueeze(0)), dim=0)
                    images.append(image)
                    gts.append(gt_image)

                    if load2gpu_on_the_fly:
                        viewpoint.load2device('cpu')
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name),
                                             image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name),
                                                 gt_image[None], global_step=iteration)

                images = torch.stack(images, dim=0)
                gts = torch.stack(gts, dim=0)
                l1_test = l1_loss(images, gts)
                psnr_test = psnr(images, gts).mean()
                if config['name'] == 'test' or len(validation_configs[0]['cameras']) == 0:
                    test_psnr = psnr_test
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

    return test_psnr
def reassign_train_val_test(train_views, val_views, test_views, train_max_time=0.9):
    # 创建新的视图列表
    new_train_views, new_val_views, new_test_views = [], [], []

    # 处理 train_views
    for view in train_views:
        if view.fid <= train_max_time:
            new_train_views.append(view)
        else:
            new_test_views.append(view)

    # 处理 val_views
    for view in val_views:
        if view.fid <= train_max_time:
            new_val_views.append(view)
        else:
            new_test_views.append(view)

    # 处理 test_views
    for i, view in enumerate(test_views):
        if view.fid > train_max_time:
            new_test_views.append(view)
        else:
            if (3 * 22 <= i < 4 * 22) or (8 * 22 <= i < 9 * 22) or (15 * 22 <= i < 16 * 22):
                new_val_views.append(view)
            else:
                new_train_views.append(view)

    return new_train_views, new_val_views, new_test_views


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[40001])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 10_000, 20_000, 30_000, 40000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('--K', type=int, default=16)
    parser.add_argument('--vel_start_time', type=float, default=0.0)
    parser.add_argument('--incremental_warmup_time', type=float, default=0.25) # period of global optimization
    parser.add_argument('--incremental_max_time', type=float, default=0.75) # max training timestamps
    parser.add_argument('--incremental_warmup_iterations', type=int, default=10000) # training iterations for global optimization
    parser.add_argument('--deform_max_time', type=float, default=0.2)
    parser.add_argument('--skip_warmup', action='store_true', help="Skip the warmup phase and load pre-trained parameters")
    
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    # network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.K)

    # All done
    print("\nTraining complete.")
