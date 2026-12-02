import torch
import sys
import uuid
import os
import json
import math
import random
import shutil
import time
from argparse import ArgumentParser, Namespace
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import torchvision
import torch.nn.functional as F

from scene import Scene, GaussianModel
from gaussian_renderer import render
from arguments import ModelParams, PipelineParams, StyleOptimizationParams
from style_utils import *
from utils.diffusion_utils import *
from utils.loss_utils import *
from utils.vgg_loss import VGGLoss
from torchvision.utils import save_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DevaTrackerMaskExtractor:
    def __init__(self, source_path, device="cuda", sam_points=None):
        self.predictor = None
        self.device = device
        self.sam_points = self._parse_sam_points(sam_points)
        self.image_dir = source_path if os.path.basename(source_path) == "images" else os.path.join(source_path, "images")

    @staticmethod
    def _parse_sam_points(point_spec):
        if not point_spec:
            return None
        coords, labels = [], []
        for item in point_spec.split(";"):
            item = item.strip()
            if not item:
                continue
            parts = [p.strip() for p in item.split(",")]
            if len(parts) != 3:
                raise ValueError("--sam_points format must be 'x,y,label;x,y,label', where label is 1 for foreground and 0 for background.")
            x, y, label = int(float(parts[0])), int(float(parts[1])), int(parts[2])
            if label not in (0, 1):
                raise ValueError("--sam_points labels must be 1 foreground or 0 background.")
            coords.append([x, y])
            labels.append(label)
        if not coords:
            return None
        return np.array(coords, dtype=np.float32), np.array(labels, dtype=np.int32)

    def _ensure_predictor(self):
        if self.predictor is not None:
            return
        from sam2.build_sam import build_sam2_video_predictor
        local_sam_pt = "/home/hbby/Code/Style/3D-Style/DCGS/pre_models/sam2/checkpoints/sam2.1_hiera_small.pt"
        config_name = "configs/sam2.1/sam2.1_hiera_s.yaml"
        self.predictor = build_sam2_video_predictor(config_name, local_sam_pt, device=self.device)

    def _mask_candidates(self, image_name):
        stem, ext = os.path.splitext(image_name)
        names = [image_name]
        if stem and stem not in names:
            names.append(stem)
        candidates = []
        for name in names:
            candidates.append(f"mask_{name}")
            if os.path.splitext(name)[1]:
                continue
            for suffix in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
                candidates.append(f"mask_{name}{suffix}")
        return candidates

    def _load_existing_masks(self, cameras, save_dir):
        if not os.path.isdir(save_dir):
            return None

        aligned_masks = []
        missing = []
        for view in cameras:
            mask_path = None
            for candidate in self._mask_candidates(view.image_name):
                path = os.path.join(save_dir, candidate)
                if os.path.isfile(path):
                    mask_path = path
                    break
            if mask_path is None:
                missing.append(view.image_name)
                continue

            mask_np = np.array(Image.open(mask_path).convert("L"))
            # Binary masks need one byte per pixel; int64 costs 8x more RAM.
            mask = torch.from_numpy(mask_np > 127)
            aligned_masks.append(mask)

        if missing:
            print(f"[Mask Cache] Found existing mask directory but {len(missing)} / {len(cameras)} required masks are missing.")
            print(f"[Mask Cache] Example missing view: {missing[0]}")
            return None

        print(f"\n[Mask Cache] Reusing {len(aligned_masks)} existing 2D masks from: {save_dir}")
        return aligned_masks

    def extract_and_save_masks(self, cameras, save_dir):
        os.makedirs(save_dir, exist_ok=True)
        cached_masks = self._load_existing_masks(cameras, save_dir)
        if cached_masks is not None:
            return cached_masks

        self._ensure_predictor()
        valid_exts = ('.jpg', '.jpeg', '.png', '.JPG', '.PNG')
        original_frame_names = sorted([f for f in os.listdir(self.image_dir) if f.endswith(valid_exts)])
        temp_video_dir = os.path.join(self.image_dir, "_tmp_sam2_video")
        os.makedirs(temp_video_dir, exist_ok=True)
        
        name_mapping = {}
        for i, name in enumerate(original_frame_names):
            seq_name = f"{i:05d}.jpg"
            name_mapping[seq_name] = name
            shutil.copy2(os.path.join(self.image_dir, name), os.path.join(temp_video_dir, seq_name))
                
        inference_state = self.predictor.init_state(video_path=temp_video_dir)
        first_frame_np = np.array(Image.open(os.path.join(temp_video_dir, "00000.jpg")).convert("RGB"))
        
        print("\n" + "="*60 + "\n[SAM2] On the first frame, left-click the target and right-click the background.\n" + "="*60)
        preview_path = os.path.join(save_dir, "sam2_first_frame.png")
        Image.fromarray(first_frame_np).save(preview_path)
        points, labels = self._internal_click(first_frame_np, preview_path) 
        self.predictor.add_new_points_or_box(inference_state, frame_idx=0, obj_id=1, points=points, labels=labels)
            
        print(f"\n[Tracker] Generating 2D masks and saving them to {save_dir}")
        tracked_masks_dict = {}
        for out_frame_idx, _, out_mask_logits in self.predictor.propagate_in_video(inference_state):
            mask_tensor = (out_mask_logits[0, 0] > 0.0).cpu()
            orig_name = name_mapping[f"{out_frame_idx:05d}.jpg"]
            tracked_masks_dict[orig_name] = mask_tensor
            mask_img = Image.fromarray((mask_tensor.numpy() * 255).astype(np.uint8))
            mask_img.save(os.path.join(save_dir, f"mask_{orig_name}"))
            
        aligned_masks = []
        for view in cameras:
            m = tracked_masks_dict.get(view.image_name)
            if m is None:
                m = torch.zeros((view.image_height, view.image_width), dtype=torch.bool)
            aligned_masks.append(m.bool())
                
        shutil.rmtree(temp_video_dir, ignore_errors=True)
        return aligned_masks

    def _internal_click(self, frame_np, preview_path=None):
        if self.sam_points is not None:
            points, labels = self.sam_points
            print(f"[SAM2] Using {len(points)} point(s) from --sam_points.")
            return points, labels

        print(f"[SAM2] matplotlib backend={plt.get_backend()}, DISPLAY={os.environ.get('DISPLAY')}")
        if preview_path:
            print(f"[SAM2] First frame saved to: {preview_path}")

        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(frame_np)
        ax.set_title("Left click: foreground, right click: background. Close the window when done.")
        coords, labels = [], []
        def onclick(event):
            if event.inaxes != ax: return
            x, y = int(event.xdata), int(event.ydata)
            if event.button == 1: 
                coords.append([x, y]); labels.append(1)
                ax.plot(x, y, 'go', markersize=8)
            elif event.button == 3: 
                coords.append([x, y]); labels.append(0)
                ax.plot(x, y, 'ro', markersize=8)
            fig.canvas.draw()
        fig.canvas.mpl_connect('button_press_event', onclick)
        try:
            manager = plt.get_current_fig_manager()
            if hasattr(manager, "set_window_title"):
                manager.set_window_title("DCGS local target selection")
            window = getattr(manager, "window", None)
            if window is not None:
                window.lift()
                window.focus_force()
                window.attributes("-topmost", True)
                window.after(1000, lambda: window.attributes("-topmost", False))
        except Exception as exc:
            print(f"[SAM2] Could not force selection window to foreground: {exc}")
        plt.show(block=True)
        if not coords:
            raise RuntimeError("No SAM2 points were selected. If the GUI window does not appear, pass points with --sam_points 'x,y,1;x,y,0'.")
        return np.array(coords, dtype=np.float32), np.array(labels, dtype=np.int32)

def extract_unet_features(train_cameras, df_model, args):
    content_feat_dir = os.path.join(args.model_path, "content_features_512")
    os.makedirs(content_feat_dir, exist_ok=True)
    text_embeds = df_model.get_text_embeds(prompt="")
    
    print("\n[Warmup] Preparing U-Net features for color warm-up and style matching...")
    for view in tqdm(train_cameras):
        save_path = os.path.join(content_feat_dir, f"view_{view.uid}.pt")
        if not os.path.exists(save_path):
            img = view.original_image.unsqueeze(0).to(device)
            img_resized = F.interpolate(img, size=(512, 512), mode='bilinear', align_corners=False)
            with torch.no_grad():
                gt_unet, _, timesteps = df_model.forward_process(img_resized, text_embeds, steps=1, target_size=(512, 512))
                torch.save({'unet_feature': gt_unet.cpu(), 'timesteps': timesteps}, save_path)
    return content_feat_dir

def set_optimization_mode(gaussian_model, mode):
    if mode == 'color':
        gaussian_model._xyz.requires_grad = False
        gaussian_model._scaling.requires_grad = False
        gaussian_model._rotation.requires_grad = False
        gaussian_model._opacity.requires_grad = False
    else:
        gaussian_model._xyz.requires_grad = True
        gaussian_model._scaling.requires_grad = True
        gaussian_model._rotation.requires_grad = True
        gaussian_model._opacity.requires_grad = True

def background_preservation_loss(image, reference, target_mask):
    if target_mask.shape[-2:] != image.shape[-2:]:
        target_mask = F.interpolate(target_mask.unsqueeze(0), size=image.shape[-2:], mode='nearest').squeeze(0)
    background_mask = 1.0 - target_mask
    pixel_error = (image - reference).abs().sum(dim=0, keepdim=True)
    return (pixel_error * background_mask).sum() / background_mask.sum().clamp_min(1)

def training(dataset, opt, pipe, df_model, style_image_path, args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    
    if not args.model_path:
        unique_str = os.getenv('OAR_JOB_ID') if os.getenv('OAR_JOB_ID') else str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as f: f.write(str(Namespace(**vars(args))))

    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    if args.point_cloud:
        gaussians.load_ply(args.point_cloud, reset_basis_dim=args.reset_basis_dim)
    
    vgg_loss_fn = VGGLoss(device=device)
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    print("\n" + "="*50 + "\n[Sanitization] Running MAD-SOR Geometry Purification...\n" + "="*50)
    with torch.no_grad():
        actual_scales = torch.exp(gaussians._scaling)
        max_scales, _ = torch.max(actual_scales, dim=1)
        opacities = gaussians.get_opacity.squeeze()

        epsilon = 1e-5
        sor = max_scales / (opacities + epsilon)

        log_sor = torch.log(sor)
        median_log_sor = torch.median(log_sor)
        mad_log_sor = torch.median(torch.abs(log_sor - median_log_sor))

        prune_threshold = median_log_sor + 2.0 * mad_log_sor

        keep_mask = log_sor <= prune_threshold
        pruned_count = (~keep_mask).sum().item()
        total_count = gaussians.get_xyz.shape[0]

        max_prune_ratio = 0.2
        prune_ratio = pruned_count / max(total_count, 1)
        if prune_ratio > max_prune_ratio:
            keep_count = max(1, int(total_count * (1.0 - max_prune_ratio)))
            threshold_by_ratio = torch.topk(log_sor, keep_count, largest=False).values[-1]
            keep_mask = log_sor <= threshold_by_ratio
            pruned_count = (~keep_mask).sum().item()

        print(f"[Sanitization] Successfully purged {pruned_count} floater points! ({(pruned_count/total_count)*100:.2f}%)")

        if pruned_count > 0:
            gaussians._xyz = torch.nn.Parameter(gaussians._xyz[keep_mask])
            gaussians._features_dc = torch.nn.Parameter(gaussians._features_dc[keep_mask])
            gaussians._features_rest = torch.nn.Parameter(gaussians._features_rest[keep_mask])
            gaussians._scaling = torch.nn.Parameter(gaussians._scaling[keep_mask])
            gaussians._rotation = torch.nn.Parameter(gaussians._rotation[keep_mask])
            gaussians._opacity = torch.nn.Parameter(gaussians._opacity[keep_mask])

            if hasattr(gaussians, "semantic_label") and gaussians.semantic_label is not None:
                gaussians.semantic_label = gaussians.semantic_label[keep_mask]
            if hasattr(gaussians, "mask") and gaussians.mask is not None:
                gaussians.mask = gaussians.mask[keep_mask]

    gaussians.training_setup(opt)
    
    print("\n[Anchoring] Caching original geometry (Opacity & Scale) for regularization...")
    original_opacity = gaussians._opacity.detach().clone()
    original_scale = gaussians._scaling.detach().clone()

    raw_cameras = scene.getTrainCameras().copy()
    sample_interval = 1 
    train_cameras = raw_cameras[::sample_interval]

    first_iter = args.start_iteration
    args.content_data_path = extract_unet_features(train_cameras, df_model, args)

    if args.mode == "local":
        print("\n" + "="*50 + "\n[Local Mode] Loading 2D Masks\n" + "="*50)
        save_2d_mask_dir = os.path.join(args.model_path, "tracked_2d_masks")
        extractor = DevaTrackerMaskExtractor(source_path=args.source_path, device="cuda", sam_points=args.sam_points)
        masks = extractor.extract_and_save_masks(train_cameras, save_2d_mask_dir)

        print("\n[Voting] Casting 2D tracked masks to 3D probabilities...")
        n_pts, num_classes = gaussians.get_xyz.shape[0], 2
        votes = torch.zeros((n_pts, num_classes), dtype=torch.float32, device="cuda")

        with torch.no_grad():
            for idx, view in enumerate(tqdm(train_cameras, desc="3D Voting")):
                raw_mask = masks[idx].to("cuda", non_blocking=True).float()
                if raw_mask.sum() == 0: continue

                pkg = render(view, gaussians, pipe, background)
                rendered_depth = pkg["depth"].squeeze()
                h_img, w_img = rendered_depth.shape

                raw_mask_tensor = raw_mask.unsqueeze(0).unsqueeze(0)
                resized_mask = F.interpolate(raw_mask_tensor, size=(h_img, w_img), mode='nearest')

                dilated_mask = F.max_pool2d(resized_mask, kernel_size=3, stride=1, padding=1)
                mask = (dilated_mask.squeeze() > 0.5).long()

                points_hom = torch.cat([gaussians.get_xyz, torch.ones(n_pts, 1, device="cuda")], dim=1)
                points_z = (points_hom @ view.world_view_transform)[:, 2]
                p_hom = points_hom @ view.full_proj_transform
                p_proj = p_hom[:, :3] / (p_hom[:, 3:4] + 1e-7)

                valid = (p_hom[:, 3] > 0.01).squeeze() & (p_proj[:, 0] >= -1.0) & (p_proj[:, 0] <= 1.0) & (p_proj[:, 1] >= -1.0) & (p_proj[:, 1] <= 1.0)
                v_idx = torch.nonzero(valid).squeeze()
                if v_idx.numel() == 0: continue

                u = (((p_proj[v_idx, 0] + 1) * w_img - 1) * 0.5).long().clamp(0, w_img - 1)
                v = (((p_proj[v_idx, 1] + 1) * h_img - 1) * 0.5).long().clamp(0, h_img - 1)

                pts_z = points_z[v_idx]
                surface_z = 1.0 / (rendered_depth[v, u] + 1e-7)
                depth_diff_abs = torch.abs(pts_z - surface_z)

                sampled_labels = mask[v, u]

                fg_mask = (sampled_labels == 1)
                if fg_mask.sum() > 10:
                    fg_diffs = depth_diff_abs[fg_mask]
                    median_diff = torch.median(fg_diffs)
                    mad = torch.median(torch.abs(fg_diffs - median_diff))
                    dynamic_threshold = median_diff + mad + 1e-3
                else:
                    dynamic_threshold = surface_z * 0.1

                dynamic_sigma = (dynamic_threshold / 3.0).clamp(min=1e-4)
                soft_w = torch.exp(- (depth_diff_abs ** 2) / (2 * dynamic_sigma ** 2))

                hard_cutoff_mask = depth_diff_abs > dynamic_threshold
                soft_w[hard_cutoff_mask] = 0.0

                base_weights = gaussians.get_opacity.squeeze()[v_idx] * soft_w
                combined_weights = base_weights

                votes.view(-1).scatter_add_(0, v_idx * num_classes + sampled_labels, combined_weights)

        fg_probs = votes[:, 1] / (votes.sum(dim=1) + 1e-8)
        gaussians.semantic_label = (fg_probs > 0.85).long()

        print(f"\n[Local Editing] Auto-locking target label (ID=1) based on SAM2 input...")
        cluster_mask = (gaussians.semantic_label == 1).float()
        if cluster_mask.sum() > 0:
            gaussians.mask = torch.clamp(cluster_mask, max=1.0)
            gaussians.apply_grad_mask(gaussians.mask)
            print(f"[Info] Applied 3D Mask to {int(gaussians.mask.sum())} points.")
        else:
            print("[Warning] No target points (ID=1) found! Falling back to global mode.")
            args.mode = "global"
        
    if args.mode == "global":
        print("\n" + "="*50 + "\n[Global Mode] Proceeding with whole-scene optimization\n" + "="*50)

    style_mask_tensor = None
    if args.style_mask:
        style_mask_tensor = (torchvision.transforms.ToTensor()(Image.open(args.style_mask).convert("L")).to(device) > 0.5).float().unsqueeze(0)

    style_image = load_image(style_image_path).to(device)
    text_embeds = df_model.get_text_embeds("")
    
    print("\nPre-computing Style Features...")
    with torch.no_grad():
        st_unet, _, _ = df_model.forward_process(F.interpolate(style_image, size=(512, 512), mode='bilinear', align_corners=False), text_embeds, steps=1, target_size=(512, 512))
    df_model.release()
    style_rgb = F.interpolate(style_image, size=(64, 64), mode='area')
    anchor_msg = "dense/all valid feature locations" if args.num_style_anchors <= 0 else str(args.num_style_anchors)
    print(f"\n[Style Anchors] Using {anchor_msg} per selected VGG block.")

    color_targets_cache, all_content_unets = {}, {}
    original_renders = {}
    debug_dir = os.path.join(args.model_path, "debug_color_targets")
    os.makedirs(debug_dir, exist_ok=True)

    print("\nGenerating Alignment Targets & Preloading U-Net Semantics...")
    for idx, view in tqdm(enumerate(train_cameras), desc="Preloading Data"):
        gt_image = view.original_image.cuda().unsqueeze(0)
        
        data = torch.load(os.path.join(args.content_data_path, f"view_{view.uid}.pt"), map_location='cpu')
        
        all_content_unets[view.uid] = data['unet_feature']
        
        with torch.no_grad():
            if args.mode == "local":
                original_renders[view.uid] = render(view, gaussians, pipe, background)["render"].cpu()
            ideal_rgb = reconstruct_rgb(
                data['unet_feature'].to(device),
                st_unet,
                F.interpolate(gt_image, (64, 64)),
                style_rgb,
                style_mask=style_mask_tensor,
                chunk_size=args.rgb_match_chunk_size
            )
            color_targets_cache[view.uid] = ideal_rgb.detach()
            
            if idx < 3: save_image(F.interpolate(ideal_rgb, (512, 512), mode='nearest'), os.path.join(debug_dir, f"target_vis_{view.uid}.png"))
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    optimize_start_time = time.perf_counter()
    progress_bar = tqdm(range(first_iter, args.iterations + 1), desc="Optimization")
    
    style_feat_dict = vgg_loss_fn.precompute_style_features(
        F.interpolate(style_image, size=(512, 512), mode='bilinear', align_corners=False), 
        blocks=[2, 3], 
        style_mask=style_mask_tensor, 
        num_anchors=args.num_style_anchors,
        save_dir=args.model_path,
        style_unet_feat=st_unet
    )

    style_start_iter = first_iter + args.color_warmup_iterations
    log_iters, log_style_losses = [], []

    for iteration in progress_bar:
        gaussians.update_learning_rate(iteration)
        view_idx = random.randint(0, len(train_cameras) - 1)
        viewpoint_cam = train_cameras[view_idx]
        
        if iteration < style_start_iter:
            stage_name = "color"
            set_optimization_mode(gaussians, stage_name)
            
            batch_indices = [view_idx] if gaussians.get_xyz.shape[0] > 2000000 else [(view_idx-1)%len(train_cameras), view_idx, (view_idx+1)%len(train_cameras), (view_idx+2)%len(train_cameras)]
            
            batch_renders, batch_targets, valid_batch = [], [], True
            for b_idx in batch_indices:
                cam = train_cameras[b_idx]
                if cam.uid not in color_targets_cache: valid_batch = False; break
                
                tgt_rgb = color_targets_cache[cam.uid]
                render_rgb = F.interpolate(render(cam, gaussians, pipe, background)["render"].unsqueeze(0), (tgt_rgb.shape[2], tgt_rgb.shape[3]), mode='area')
                
                batch_renders.append(render_rgb)
                batch_targets.append(tgt_rgb)

            if not valid_batch: gaussians.optimizer.zero_grad(); continue
            grid_render = torch.cat([torch.cat([batch_renders[0], batch_renders[1]], dim=3), torch.cat([batch_renders[2], batch_renders[3]], dim=3)], dim=2) if len(batch_renders) == 4 else batch_renders[0]
            grid_target = torch.cat([torch.cat([batch_targets[0], batch_targets[1]], dim=3), torch.cat([batch_targets[2], batch_targets[3]], dim=3)], dim=2) if len(batch_targets) == 4 else batch_targets[0]

            loss_color = F.l1_loss(grid_render, grid_target) * 5.0
            loss_color.backward()
            
            progress_bar.set_postfix({"Stage": stage_name, "L_color": f"{loss_color.item():.4f}"})

        else:
            stage_name = "style"
            set_optimization_mode(gaussians, stage_name)

            render_pkg = render(viewpoint_cam, gaussians, pipe, background)
            image = render_pkg["render"]
            image_512 = F.interpolate(image.unsqueeze(0), size=(512, 512), mode='bilinear', align_corners=False)
            current_content_mask = None
            raw_content_mask = None
            if args.mode == "local":
                target_2d_mask = masks[view_idx].to(device).float()
                raw_content_mask = target_2d_mask.unsqueeze(0)
                current_content_mask = F.interpolate(raw_content_mask.unsqueeze(0), size=(512, 512), mode='nearest')
                
            curr_content_unet = all_content_unets[viewpoint_cam.uid].to(device)
            
            loss_vgg_style = vgg_loss_fn(
                input_img=image_512, 
                style_feat_dict=style_feat_dict,
                content_mask=current_content_mask, 
                style_mask=style_mask_tensor, 
                blocks=[2, 3],
                content_unet_feat=curr_content_unet,
                color_weight=args.color_weight,
                semantic_weight=args.semantic_weight,
                use_context=args.nnfm_mode == "cas"
            )
            image_with_batch = image.unsqueeze(0)
            w_variance = torch.mean(torch.pow(image_with_batch[:, :, :, :-1] - image_with_batch[:, :, :, 1:], 2))
            h_variance = torch.mean(torch.pow(image_with_batch[:, :, :-1, :] - image_with_batch[:, :, 1:, :], 2))
            loss_tv = (h_variance + w_variance) / 2.0

            loss_background_preservation = torch.tensor(0.0, device=device)
            if raw_content_mask is not None:
                reference = original_renders[viewpoint_cam.uid].to(image.device)
                loss_background_preservation = background_preservation_loss(image, reference, raw_content_mask)

            loss_opacity_reg = torch.mean(torch.relu(gaussians._opacity - original_opacity))
            loss_scale_reg = torch.mean(torch.relu(gaussians._scaling - original_scale))
            
            loss_rec = loss_tv + loss_opacity_reg + loss_scale_reg + loss_background_preservation * 100.0
            
            loss_style = loss_vgg_style * 5.0
            loss = loss_style + loss_rec

            loss.backward()

            log_iters.append(iteration)
            log_style_losses.append(loss_vgg_style.item())

            with torch.no_grad():
                actual_scales = torch.exp(gaussians._scaling)
                max_scales, _ = torch.max(actual_scales, dim=1)

                sky_threshold = torch.quantile(max_scales.float(), 0.98)
                giant_mask = max_scales > sky_threshold

                if giant_mask.sum() > 0:
                    if gaussians._features_dc.grad is not None:
                        gaussians._features_dc.grad[giant_mask] = 0.0
                    if gaussians._features_rest.grad is not None:
                        gaussians._features_rest.grad[giant_mask] = 0.0

            progress_bar.set_postfix({
                "Stage": stage_name,
                "L_sty": f"{loss_vgg_style.item():.4f}",
                "L_rec": f"{loss_rec.item():.4f}"
            })

        gaussians.optimizer.step()
        gaussians.optimizer.zero_grad()
        if iteration in args.save_iterations:
            tqdm.write(f"[ITER {iteration}] Saving {gaussians.get_xyz.shape[0]:,} Gaussians...")
            sys.stdout.flush()
            scene.save(iteration)
            tqdm.write(f"[ITER {iteration}] Saved point_cloud.ply")
            sys.stdout.flush()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    optimize_seconds = time.perf_counter() - optimize_start_time
    peak_gpu_memory_allocated_mb = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        if torch.cuda.is_available()
        else 0.0
    )
    peak_gpu_memory_reserved_mb = (
        torch.cuda.max_memory_reserved() / (1024.0 ** 2)
        if torch.cuda.is_available()
        else 0.0
    )
    stats_path = os.path.join(args.model_path, "optimization_stats.json")
    with open(stats_path, "w") as f:
        json.dump({
            "optimization_seconds": optimize_seconds,
            "peak_gpu_memory_allocated_mb": peak_gpu_memory_allocated_mb,
            "peak_gpu_memory_reserved_mb": peak_gpu_memory_reserved_mb,
            "start_iteration": int(first_iter),
            "end_iteration": int(args.iterations),
            "color_warmup_iterations": int(args.color_warmup_iterations),
            "num_style_anchors": int(args.num_style_anchors),
        }, f, indent=2)
    print(
        f"\n[Timing] Optimization loop time: {optimize_seconds:.2f}s | "
        f"peak CUDA allocated: {peak_gpu_memory_allocated_mb:.1f} MB"
    )

if __name__ == "__main__":
    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = StyleOptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--mode", type=str, choices=["local", "global"], default="global")
    parser.add_argument("--point_cloud", type=str, required=True)
    parser.add_argument("--style", type=str, required=True)
    parser.add_argument("--style_mask", type=str, default=None)
    parser.add_argument("--sam_points", type=str, default=None, help="Optional local SAM points as 'x,y,label;x,y,label', with label 1 foreground and 0 background.")
    parser.add_argument("--nnfm_mode", type=str, choices=["cas", "vanilla"], default="cas", help="Choose the NNFM mode: context-aware sparse (cas) or vanilla.")
    parser.add_argument("--color_weight", type=float, default=0.25)
    parser.add_argument("--semantic_weight", type=float, default=1.0)
    parser.add_argument("--start_iteration", type=int, default=30001)
    parser.add_argument("--color_warmup_iterations", type=int, default=100)
    parser.add_argument("--rgb_match_chunk_size", type=int, default=1024)
    parser.add_argument("--num_style_anchors", type=int, default=4096, help="Number of sampled style feature anchors per selected VGG block. Use <=0 for dense/all valid anchors.")
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30800])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained_model_path", type=str, default="pre_models/stable-diffusion-v1-5")
    parser.add_argument("--reset_basis_dim", type=int, default=0)
    args = parser.parse_args(sys.argv[1:])
    
    training(lp.extract(args), op.extract(args), pp.extract(args), DiffusionModel(pretrained_model_path=args.pretrained_model_path), args.style, args)
