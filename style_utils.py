import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import torch
from transformers import CLIPTextModel, CLIPTokenizer
from tqdm import tqdm
from torchvision.transforms import ToTensor
import torch.nn.functional as F
from skimage.exposure import match_histograms
from gaussian_renderer import render
import matplotlib.pyplot as plt
import numpy as np
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Testing
def load_image(image_path, size=None, mode="RGB"):
        img = Image.open(image_path).convert(mode)
        if size is None:
            width, height = img.size
            new_width = (width // 64) * 64
            new_height = (height // 64) * 64
            size = (new_width, new_height)
        img = img.resize(size, Image.BICUBIC)
        return ToTensor()(img).unsqueeze(0)

def load_and_visualize_mask(merged_masks):
    merged_mask = merged_masks[0].cpu().numpy()
    min_value = np.min(merged_mask)
    max_value = np.max(merged_mask)
    print(f"Minimum value in merged mask: {min_value}")
    print(f"Maximum value in merged mask: {max_value}")
    plt.imshow(merged_mask, cmap='jet', interpolation='nearest')
    plt.colorbar()
    plt.title('Merged Semantic Mask Visualization')
    plt.show()

def load_semantic_masks(mask_dir):
    mask_files = sorted(os.listdir(mask_dir))
    masks = []
    for i, mask_file in enumerate(mask_files):
        mask_path = os.path.join(mask_dir, mask_file)
        if mask_path.endswith('.JPG') or mask_path.endswith('.jpg') or mask_path.endswith('.png'):
            mask = Image.open(mask_path).convert("L")  
            mask = np.array(mask)
            # if i == 0: 
            #     visualize_zero_regions(mask, mask_file)
            mask = mask + 1 
            masks.append(torch.tensor(mask, dtype=torch.long).to(device))
    return masks

def debug_semantic_labels(gaussians, prefix=""):
    if not hasattr(gaussians, "semantic_label") or gaussians.semantic_label.numel() == 0:
        print(f"[{prefix}] Warning: GaussianModel has no semantic labels.")
        return
    labels = gaussians.semantic_label.flatten() # (N,)

    print(f"\n[{prefix}] Semantic label statistics:")
    print(f"  Gaussian count: {labels.numel()}")
    min_lbl, max_lbl = int(labels.min().item()), int(labels.max().item())
    print(f"  Label range: [{min_lbl}, {max_lbl}]")
    unique_labels = torch.unique(labels)
    print(f"  Unique labels: {unique_labels.numel()}")
    
    print("  Most frequent labels (top 10):")
    hist = torch.bincount(labels.cpu())
    top_counts, top_indices = torch.topk(hist, k=min(10, len(hist)))
    for idx, count in zip(top_indices, top_counts):
        if count > 0:
            print(f"    Label {idx.item()}: {count.item()} points")

def visualize_semantic_projection(scene, gaussians, num_views=3, save_path=None):
    print(f"[Visualizer] Generating semantic projections for {num_views} views...")
    
    points_3d = gaussians.get_xyz.detach() # (N, 3) GPU tensor
    semantic_labels = gaussians.semantic_label.detach().cpu().numpy() # (N,)
    n_points = points_3d.shape[0]

    colors = np.zeros((n_points, 3)) 
    
    unique_labels = np.unique(semantic_labels)
    num_classes = len(unique_labels)
    
    cmap_name = 'tab20' if num_classes <= 20 else 'gist_ncar'
    cmap = plt.get_cmap(cmap_name, num_classes + 1)
    
    print(f"[Visualizer] Found {num_classes} semantic classes. Using high-contrast colormap: {cmap_name}")

    np.random.seed(42) 
    permuted_indices = np.random.permutation(num_classes)
    
    for i, label in enumerate(unique_labels):
        if label == 0:
            colors[semantic_labels == 0] = [0, 0, 0]
            continue
            
        color_index = permuted_indices[i]
        
        if cmap_name == 'tab20':
            c_vals = cmap(color_index / 20.0)[:3]
        else:
            c_vals = cmap(color_index / num_classes)[:3]
            
        colors[semantic_labels == label] = c_vals

    cameras = scene.getTrainCameras()
    num_views = min(num_views, len(cameras))
    
    points_hom = torch.cat([points_3d, torch.ones(n_points, 1, device=points_3d.device)], dim=1)

    for i in range(num_views):
        view = cameras[i]
        
        p_hom = points_hom @ view.full_proj_transform
        p_w = p_hom[:, 3:4]
        p_proj = p_hom[:, :3] / (p_w + 1e-7)
        
        mask = (p_w.squeeze() > 0.01) & \
               (p_proj[:, 0] >= -1.0) & (p_proj[:, 0] <= 1.0) & \
               (p_proj[:, 1] >= -1.0) & (p_proj[:, 1] <= 1.0)
        
        valid_indices = torch.nonzero(mask).squeeze()
        if valid_indices.numel() == 0:
            print(f"View {i}: No visible points. Skipping.")
            continue
            
        valid_p_proj = p_proj[valid_indices]
        valid_depth = p_w[valid_indices].squeeze()
        valid_colors = colors[valid_indices.cpu().numpy()]
        
        x = ((valid_p_proj[:, 0] + 1) * view.image_width - 1) * 0.5
        y = ((valid_p_proj[:, 1] + 1) * view.image_height - 1) * 0.5
        
        x = x.cpu().numpy()
        y = y.cpu().numpy()
        depth = valid_depth.cpu().numpy()
        
        sort_idx = np.argsort(depth)[::-1]
        
        x_sorted = x[sort_idx]
        y_sorted = y[sort_idx]
        c_sorted = valid_colors[sort_idx]
        
        plt.figure(figsize=(10, 8))
        plt.imshow(np.ones((view.image_height, view.image_width, 3)))
        
        plt.scatter(x_sorted, y_sorted, c=c_sorted, s=1.0, edgecolors='none')
        
        plt.title(f"Semantic Projection - Cam {view.uid} (Map: {cmap_name})")
        plt.axis('off')
        
        plt.xlim(0, view.image_width)
        plt.ylim(view.image_height, 0)
        
        plt.tight_layout()
        if save_path:
            save_name = f"{save_path}_view_{i}.png"
            plt.savefig(save_name, dpi=150)
            print(f"Saved: {save_name}")
        plt.show()

def refine_zero_labels(scene, gaussians, num_classes, k=3, max_dist=2.0):
    print(f"\n[Refine] Refining points with label 0 using KNN (k={k}, max_dist={max_dist})...")
    xyz = gaussians.get_xyz.detach() # [N, 3]
    labels = gaussians.semantic_label.detach() # [N]
    zero_mask = (labels == 0)
    non_zero_mask = ~zero_mask
    
    zero_indices = torch.nonzero(zero_mask).squeeze()    
    non_zero_xyz = xyz[non_zero_mask]                     
    non_zero_labels = labels[non_zero_mask]               
    num_zero = zero_indices.numel()
    num_database = non_zero_xyz.shape[0]

    print(f" -> Points to refine (label = 0): {num_zero}")
    print(f" -> Reference points (label != 0): {num_database}")

    if num_zero == 0:
        print(" -> No points with label 0. Nothing to refine.")
        return
    if num_database < k:
        print(" -> Not enough reference points for KNN refinement.")
        return
    chunk_size = 4096 
    refined_labels = labels.clone()
    for start_idx in tqdm(range(0, num_zero, chunk_size), desc="KNN Refinement"):
        end_idx = min(start_idx + chunk_size, num_zero)
        current_indices = zero_indices[start_idx:end_idx] # [B]
        query_xyz = xyz[current_indices] # [B, 3]
        dists = torch.cdist(query_xyz, non_zero_xyz) # [B, L]
        k_dists, k_indices = torch.topk(dists, k=k, dim=1, largest=False)
        neighbor_labels = non_zero_labels[k_indices]
        epsilon = 1e-8
        weights = 1.0 / (k_dists + epsilon) # [B, k]
        vote_scores = torch.zeros((end_idx - start_idx, num_classes), device="cuda")
        
        for i_k in range(k):
        
            lbl = neighbor_labels[:, i_k] 
            w = weights[:, i_k]          
            
            vote_scores.scatter_add_(1, lbl.unsqueeze(1), w.unsqueeze(1))
            
        best_labels = torch.argmax(vote_scores, dim=1) # [B]
        
        min_dist = k_dists[:, 0]
        valid_mask = min_dist < max_dist
        
        final_chunk_labels = torch.zeros_like(best_labels) 
        final_chunk_labels[valid_mask] = best_labels[valid_mask]
        

        refined_labels[current_indices] = final_chunk_labels
    gaussians.semantic_label = refined_labels
    print("[Refine] Label refinement complete.")
    unique, counts = torch.unique(refined_labels, return_counts=True)
    print(f"Stats: {dict(zip(unique.tolist(), counts.tolist()))}")


def visualize_zero_regions(mask_np, filename=""):
    H, W = mask_np.shape
    vis_img = np.zeros((H, W, 3), dtype=np.uint8)
    
    zero_mask = (mask_np == 0)
    
    zero_count = np.sum(zero_mask)
    if zero_count > 0:
        print(f"[{filename}] Displaying {zero_count} zero-valued pixels in red.")
        
        vis_img[zero_mask] = [255, 0, 0]
        
        plt.figure(figsize=(6, 6))
        plt.imshow(vis_img)
        plt.title(f"Zero Regions (Red) - {filename}")
        plt.axis('off')
        plt.show()
    else:
        print(f"[{filename}] No zero-valued pixels found.")


def reconstruct_rgb_from_features(content_feat, style_feat, style_rgb_64, style_mask=None):
    """
    Args:
        content_feat: [1, C, 64, 64]
        style_feat:   [1, C, 64, 64]
        style_rgb_64: [1, 3, 64, 64]
        style_mask:   [1, 1, H, W] or None
    """
    B, C, H, W = content_feat.shape
    
    # [B, C, H, W] -> [B, HW, C]
    c_flat = F.normalize(content_feat, dim=1).view(B, C, -1).permute(0, 2, 1)
    # [B, C, H, W] -> [B, C, HW]
    s_flat = F.normalize(style_feat, dim=1).view(B, C, -1)
    
    sim_matrix = torch.bmm(c_flat, s_flat)
    
    if style_mask is not None:
        s_mask_64 = F.interpolate(style_mask, size=(H, W), mode='nearest')
        s_mask_flat = s_mask_64.view(B, 1, -1)
        
        if sim_matrix.dtype == torch.float16:
            min_val = -10000.0
        else:
            min_val = -1e9
            
        sim_matrix = sim_matrix.masked_fill(s_mask_flat < 0.5, min_val)
    # ==========================================
    
    best_indices = torch.argmax(sim_matrix, dim=2)
    
    s_rgb_flat = style_rgb_64.view(B, 3, -1)
    idx_expanded = best_indices.unsqueeze(1).expand(-1, 3, -1)
    ideal_rgb_flat = torch.gather(s_rgb_flat, 2, idx_expanded)
    
    ideal_rgb = ideal_rgb_flat.view(B, 3, H, W)
    
    return ideal_rgb

def reconstruct_rgb(
    content_feat, 
    style_feat, 
    content_rgb_64,
    style_rgb_64, 
    style_mask=None,
    weights=None,
    chunk_size=None
):
    if weights is None:
        weights = {'feat': 1.0, 'rgb': 0.5}

    B, C, H, W = content_feat.shape
    num_pixels = H * W
    if chunk_size is None or chunk_size <= 0:
        chunk_size = num_pixels
    
    c_flat = F.normalize(content_feat, dim=1).view(B, C, -1).permute(0, 2, 1)
    s_flat = F.normalize(style_feat, dim=1).view(B, C, -1)
    c_rgb_flat = content_rgb_64.view(B, 3, -1).permute(0, 2, 1)
    s_rgb_flat_t = style_rgb_64.view(B, 3, -1).permute(0, 2, 1)

    s_mask_flat = None
    if style_mask is not None:
        s_mask_64 = F.interpolate(style_mask, size=(H, W), mode='nearest')
        s_mask_flat = s_mask_64.view(B, 1, -1)

    best_indices_chunks = []
    for start_idx in range(0, num_pixels, chunk_size):
        end_idx = min(start_idx + chunk_size, num_pixels)
        sim_feat = torch.bmm(c_flat[:, start_idx:end_idx], s_flat)
        dist_rgb = torch.cdist(c_rgb_flat[:, start_idx:end_idx], s_rgb_flat_t, p=2)
        score = weights['feat'] * sim_feat - weights['rgb'] * dist_rgb

        if s_mask_flat is not None:
            min_val = -1e4 if score.dtype == torch.float16 else -1e9
            score = score.masked_fill(s_mask_flat < 0.5, min_val)

        best_indices_chunks.append(torch.argmax(score, dim=2))

    best_indices = torch.cat(best_indices_chunks, dim=1)
    s_rgb_flat_src = style_rgb_64.view(B, 3, -1)
    idx_expanded = best_indices.unsqueeze(1).expand(-1, 3, -1)
    ideal_rgb_flat = torch.gather(s_rgb_flat_src, 2, idx_expanded)
    
    return ideal_rgb_flat.view(B, 3, H, W)

from matplotlib.patches import Patch
def visualize_semantic_labels(scene, gaussians, pipe, background, device):
    print("\n[Visualizer] Generating High-Contrast Semantic Map...")
    
    with torch.no_grad():
        vis_cam = scene.getTrainCameras()[0]
        
        if not hasattr(gaussians, "semantic_label") or gaussians.semantic_label is None:
            print("[Visualizer] Warning: No semantic labels found in GaussianModel. Skipping visualization.")
            return

        labels = gaussians.semantic_label.squeeze() 
        unique_ids = torch.unique(labels).cpu().numpy().astype(int)
        num_classes = len(unique_ids)
        
        cmap = plt.get_cmap("gist_ncar", num_classes + 1)
        
        np.random.seed(42)
        permuted_indices = np.random.permutation(num_classes)
        
        label_colors_tensor = torch.zeros((labels.shape[0], 3), device=device)
        legend_patches = []
        
        print(f"[Visualizer] Found {len(unique_ids)} unique semantic labels. Assigning distinct colors...")
        
        for i, uid in enumerate(unique_ids):
            color_idx = permuted_indices[i]
            c_vals = cmap(color_idx / num_classes)[:3] 
            
            mask = (labels == uid)
            label_colors_tensor[mask] = torch.tensor(c_vals, dtype=torch.float32, device=device)
            
            legend_patches.append(Patch(color=c_vals, label=f"ID: {uid}"))
            
        pkg = render(vis_cam, gaussians, pipe, background, override_color=label_colors_tensor)
        sem_image = pkg["render"].permute(1, 2, 0).cpu().numpy() # [H, W, 3]
        
        gt_image = vis_cam.original_image.permute(1, 2, 0).cpu().numpy()
        
        if gt_image.shape != sem_image.shape:
            h, w = sem_image.shape[:2]
            gt_tensor = torch.from_numpy(gt_image).permute(2,0,1).unsqueeze(0).to(device)
            gt_resized = F.interpolate(gt_tensor, size=(h, w), mode='bilinear', align_corners=False)
            gt_image = gt_resized.squeeze(0).permute(1, 2, 0).cpu().numpy()

        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        
        axes[0].imshow(np.clip(gt_image, 0, 1))
        axes[0].axis('off')
        axes[0].set_title(f"Original RGB (View: {vis_cam.uid})", fontsize=14)
        
        axes[1].imshow(np.clip(sem_image, 0, 1))
        axes[1].axis('off')
        axes[1].set_title("Semantic Segmentation Mask", fontsize=14)
        
        ncol = 2 if num_classes > 10 else 1
        axes[1].legend(handles=legend_patches, title="Semantic Labels", 
                       bbox_to_anchor=(1.05, 1), loc='upper left', 
                       borderaxespad=0., fontsize=12, ncol=ncol)
        
        vis_save_path = os.path.join(scene.model_path, "semantic_label_vis.png")
        plt.tight_layout()
        plt.savefig(vis_save_path, dpi=100)
        plt.close()
        print(f"[Visualizer] High-contrast visualization saved to: {vis_save_path}\n")
