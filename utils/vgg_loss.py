import torch
from torchvision.models import vgg16, VGG16_Weights
import torch.nn.functional as F


def calc_l2_dist(a, b):
    a_sq = (a ** 2).sum(1, keepdim=True).transpose(2, 1) # [B, N_a, 1]
    b_sq = (b ** 2).sum(1, keepdim=True)                 # [B, 1, N_b]
    ab = torch.matmul(a.transpose(2, 1), b)              # [B, N_a, N_b]
    dist = torch.clamp(a_sq + b_sq - 2.0 * ab, min=0.0)
    return dist

def argmin_cos_distance(a, b, a_unet=None, b_unet=None, a_color=None, b_color=None, w_sem=0.5, w_color=0.0, use_context=True):
    b_norm = ((b * b).sum(1, keepdims=True) + 1e-8).sqrt()
    b = b / (b_norm + 1e-8)

    if b_unet is not None:
        b_unet_norm = ((b_unet * b_unet).sum(1, keepdims=True) + 1e-8).sqrt()
        b_unet = b_unet / (b_unet_norm + 1e-8)

    z_best = []
    loop_batch_size = int(1e8 / b.shape[-1])
    if loop_batch_size < 1: loop_batch_size = 1
    
    for i in range(0, a.shape[-1], loop_batch_size):
        a_batch = a[..., i : i + loop_batch_size]
        a_batch_norm = ((a_batch * a_batch).sum(1, keepdims=True) + 1e-8).sqrt()
        a_batch = a_batch / (a_batch_norm + 1e-8)
        
        d_mat = 1.0 - torch.matmul(a_batch.transpose(2, 1), b)
        
        if use_context and a_unet is not None and b_unet is not None:
            a_u_batch = a_unet[..., i : i + loop_batch_size]
            a_u_batch_norm = ((a_u_batch * a_u_batch).sum(1, keepdims=True) + 1e-8).sqrt()
            a_u_batch = a_u_batch / (a_u_batch_norm + 1e-8)
            d_mat_unet = 1.0 - torch.matmul(a_u_batch.transpose(2, 1), b_unet)
            d_mat += w_sem * d_mat_unet
            
        if use_context and a_color is not None and b_color is not None:
            a_c_batch = a_color[..., i : i + loop_batch_size]
            d_mat_color = calc_l2_dist(a_c_batch, b_color)
            d_mat += w_color * d_mat_color
        
        z_best_batch = torch.argmin(d_mat, 2)
        z_best.append(z_best_batch)
        
    z_best = torch.cat(z_best, dim=-1)
    return z_best

def nn_feat_replace(a, b_flat, a_unet=None, b_unet_flat=None, a_color=None, b_color_flat=None, color_weight=0.1, semantic_weight=0.5, use_context=True):
    n, c, h, w = a.size()
    a_flat = a.view(n, c, -1)

    if a_unet is not None:
        a_u_rsz = F.interpolate(a_unet, size=(h, w), mode='bilinear', align_corners=False)
        a_unet_flat = a_u_rsz.view(n, a_u_rsz.shape[1], -1)
    else: a_unet_flat = None

    if a_color is not None:
        a_c_rsz = F.interpolate(a_color, size=(h, w), mode='area')
        a_color_flat = a_c_rsz.view(n, a_c_rsz.shape[1], -1)
    else: a_color_flat = None
    
    z_new = []
    for i in range(n):
        a_i = a_flat[i : i + 1]
        b_i = b_flat[i : i + 1]
        a_u_i = a_unet_flat[i:i+1] if a_unet_flat is not None else None
        b_u_i = b_unet_flat[i:i+1] if b_unet_flat is not None else None
        a_c_i = a_color_flat[i:i+1] if a_color_flat is not None else None
        b_c_i = b_color_flat[i:i+1] if b_color_flat is not None else None

        z_best = argmin_cos_distance(a_i, b_i, a_u_i, b_u_i, a_c_i, b_c_i, w_sem=semantic_weight, w_color=color_weight, use_context=use_context)
        z_best = z_best.unsqueeze(1).repeat(1, c, 1)
        feat = torch.gather(b_i, 2, z_best)
        z_new.append(feat)

    z_new = torch.cat(z_new, 0)
    z_new = z_new.view(n, c, h, w)
    return z_new

def _resize_loss_mask(mask, size, dtype):
    if mask is None:
        return None
    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1)
    mask = mask.float()
    if mask.shape[-2:] != size:
        mask = F.interpolate(mask, size=size, mode='nearest')
    return mask.to(dtype=dtype)

def _masked_loss_map_mean(loss_map, mask=None):
    if mask is None:
        return loss_map.mean()

    mask = _resize_loss_mask(mask, loss_map.shape[-2:], loss_map.dtype).squeeze(1)
    return (loss_map * mask).sum() / (mask.sum() + 1e-8)

def cos_loss(a, b, mask=None):
    a_norm = (a * a).sum(1, keepdims=True).sqrt()
    b_norm = (b * b).sum(1, keepdims=True).sqrt()
    a_tmp = a / (a_norm + 1e-8)
    b_tmp = b / (b_norm + 1e-8)
    cossim = (a_tmp * b_tmp).sum(1) 
    cos_d = 1.0 - cossim            

    return _masked_loss_map_mean(cos_d, mask)

class VGGLoss(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.vgg = vgg16(weights=VGG16_Weights.DEFAULT).features.eval().to(device)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))
        self.block_indexes = [[1, 3], [6, 8], [11, 13, 15], [18, 20, 22], [25, 27, 29]]

    def get_feats(self, x, layers):
        x = (x - self.mean) / self.std 
        final_ix = max(layers)
        outputs = []
        for ix, layer in enumerate(self.vgg):
            x = layer(x)
            if ix in layers:
                outputs.append(x)
            if ix == final_ix: break
        return outputs

    def precompute_style_features(self, style_img, blocks=[2], style_mask=None, num_anchors=2048, save_dir=None, style_unet_feat=None):
        blocks = sorted(blocks)
        target_layers = []
        for block in blocks: target_layers += self.block_indexes[block]
        ix_map = {layer_idx: i for i, layer_idx in enumerate(target_layers)}
        
        with torch.no_grad():
            style_feats_all = self.get_feats(style_img, target_layers)
            
        style_feat_dict = {}
        for block in blocks:
            layers = self.block_indexes[block]
            s_feats = torch.cat([style_feats_all[ix_map[ix]] for ix in layers], 1)
            B, C, H, W = s_feats.shape
            s_feats_flat = s_feats.view(B, C, -1) 
            
            s_color = F.interpolate(style_img, size=(H, W), mode='area')
            s_color_flat = s_color.view(B, 3, -1)
            
            if style_unet_feat is not None:
                s_unet_resized = F.interpolate(style_unet_feat, size=(H, W), mode='bilinear', align_corners=False)
                s_unet_flat = s_unet_resized.view(B, s_unet_resized.shape[1], -1)
            else:
                s_unet_flat = None
            
            if style_mask is not None:
                mask_resized = F.interpolate(style_mask, size=(H, W), mode='nearest').view(-1)
                valid_indices = torch.nonzero(mask_resized > 0.5).squeeze()
                if valid_indices.numel() > 0:
                    s_feats_valid = s_feats_flat[:, :, valid_indices]
                    s_unet_valid = s_unet_flat[:, :, valid_indices] if s_unet_flat is not None else None
                    s_color_valid = s_color_flat[:, :, valid_indices]
                else:
                    s_feats_valid = s_feats_flat; s_unet_valid = s_unet_flat
                    s_color_valid = s_color_flat
            else:
                s_feats_valid = s_feats_flat; s_unet_valid = s_unet_flat
                s_color_valid = s_color_flat
                
            total_valid_points = s_feats_valid.shape[2]
            if num_anchors is not None and num_anchors > 0 and total_valid_points > num_anchors:
                rand_idx = torch.randperm(total_valid_points, device=s_feats_valid.device)[:num_anchors]
                s_feats_sampled = s_feats_valid[:, :, rand_idx]
                s_unet_sampled = s_unet_valid[:, :, rand_idx] if s_unet_valid is not None else None
                s_color_sampled = s_color_valid[:, :, rand_idx]
            else:
                s_feats_sampled = s_feats_valid
                s_unet_sampled = s_unet_valid
                s_color_sampled = s_color_valid

            style_feat_dict[block] = {
                'vgg': s_feats_sampled.detach(),
                'unet': s_unet_sampled.detach() if s_unet_sampled is not None else None,
                'color': s_color_sampled.detach(),
            }
        return style_feat_dict

    def forward(self, input_img, style_feat_dict, content_mask=None, style_mask=None, blocks=[2], content_unet_feat=None, guidance_color_img=None, color_weight=0.1, semantic_weight=0.5, use_context=True):
        blocks = sorted(blocks)
        target_layers = []
        for block in blocks: target_layers += self.block_indexes[block]
        target_layers = sorted(set(target_layers))
        ix_map = {layer_idx: i for i, layer_idx in enumerate(target_layers)}

        input_feats_all = self.get_feats(input_img, target_layers)
        total_style_loss = input_img.new_tensor(0.0)
        c_color_src = guidance_color_img if guidance_color_img is not None else input_img

        for block in blocks:
            layers = self.block_indexes[block]
            x_feats = torch.cat([input_feats_all[ix_map[ix]] for ix in layers], 1)

            if style_feat_dict is not None and block in style_feat_dict:
                s_vgg = style_feat_dict[block]['vgg']
                s_unet = style_feat_dict[block]['unet']
                s_color = style_feat_dict[block]['color']
                
                target_feats = nn_feat_replace(x_feats, s_vgg, 
                                               a_unet=content_unet_feat, b_unet_flat=s_unet,
                                               a_color=c_color_src, b_color_flat=s_color,
                                               color_weight=color_weight,
                                               semantic_weight=semantic_weight,
                                               use_context=use_context)
                total_style_loss += cos_loss(x_feats, target_feats, mask=content_mask)

        return total_style_loss
