# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
from functools import partial

import mlx.core as mx
import mlx.nn as nn

from vjepa2_mlx.utils.modules import Block
from vjepa2_mlx.utils.patch_embed import PatchEmbed, PatchEmbed3D
from vjepa2_mlx.utils.pos_embs import get_2d_sincos_pos_embed, get_3d_sincos_pos_embed


def trunc_normal_(arr, std=0.02):
    """Initialize array with truncated normal distribution"""
    shape = arr.shape
    tmp = mx.random.normal(shape) * std
    # Truncate to [-2*std, 2*std]
    tmp = mx.clip(tmp, -2 * std, 2 * std)
    return tmp


def apply_masks(x, masks):
    """Apply masks to input tensor"""
    if masks is None:
        return x
    
    B, N, C = x.shape
    for mask in masks:
        # Create a boolean mask
        keep_mask = mx.ones((B, N), dtype=mx.bool_)
        keep_mask = mx.scatter(keep_mask, mask, mx.zeros_like(mask, dtype=mx.bool_), axis=1)
        # Apply mask
        x = x * keep_mask[:, :, None]
    
    return x


class VisionTransformer(nn.Module):
    """Vision Transformer for MLX"""

    def __init__(
        self,
        img_size=(224, 224),
        patch_size=16,
        num_frames=1,
        tubelet_size=2,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        init_std=0.02,
        out_layers=None,
        uniform_power=False,
        use_silu=False,
        wide_silu=True,
        use_rope=False,
        handle_nonsquare_inputs=True,
        **kwargs
    ):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.out_layers = out_layers
        self.handle_nonsquare_inputs = handle_nonsquare_inputs

        if type(img_size) is int:
            img_size = (img_size, img_size)
        self.img_height, self.img_width = img_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.is_video = num_frames > 1

        # Stochastic depth decay rule
        dpr = [float(x) for x in mx.linspace(0, drop_path_rate, depth)]

        # Tokenize pixels with convolution
        if self.is_video:
            self.patch_embed = PatchEmbed3D(
                patch_size=patch_size, tubelet_size=tubelet_size, in_chans=in_chans, embed_dim=embed_dim
            )
            self.num_patches = (num_frames // tubelet_size) * (img_size[0] // patch_size) * (img_size[1] // patch_size)
        else:
            self.patch_embed = PatchEmbed(patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
            self.num_patches = (img_size[0] // patch_size) * (img_size[1] // patch_size)

        # Position embedding
        self.uniform_power = uniform_power
        self.use_rope = use_rope
        if self.use_rope:
            self.pos_embed = None
        else:
            pos_embed_data = mx.zeros((1, self.num_patches, embed_dim))
            self._init_pos_embed(pos_embed_data)
            self.pos_embed = pos_embed_data

        # Attention Blocks
        self.blocks = [
            Block(
                use_rope=use_rope,
                grid_size=img_size[0] // patch_size,
                grid_depth=num_frames // tubelet_size,
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                use_silu=use_silu,
                wide_silu=wide_silu,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
            )
            for i in range(depth)
        ]
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)  # Match PyTorch eps

        # Initialize weights
        self.init_std = init_std
        self._init_weights()
        self._rescale_blocks()

    def _init_pos_embed(self, pos_embed):
        embed_dim = pos_embed.shape[-1]
        grid_size = self.img_height // self.patch_size
        if self.is_video:
            grid_depth = self.num_frames // self.tubelet_size
            sincos = get_3d_sincos_pos_embed(
                embed_dim, grid_size, grid_depth, cls_token=False, uniform_power=self.uniform_power
            )
        else:
            sincos = get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False)
        pos_embed[:] = mx.array(sincos)[None, :, :]

    def _init_weights(self):
        """Initialize weights for MLX model"""
        for block in self.blocks:
            # Initialize linear layers with truncated normal
            for name, module in block.named_modules():
                if isinstance(module, nn.Linear):
                    module.weight = trunc_normal_(module.weight, std=self.init_std)
                    if module.bias is not None:
                        module.bias = mx.zeros_like(module.bias)

    def _rescale_blocks(self):
        def rescale(param, layer_id):
            return param / math.sqrt(2.0 * layer_id)

        for layer_id, layer in enumerate(self.blocks):
            layer.attn.proj.weight = rescale(layer.attn.proj.weight, layer_id + 1)
            layer.mlp.fc2.weight = rescale(layer.mlp.fc2.weight, layer_id + 1)

    def get_num_layers(self):
        return len(self.blocks)

    def __call__(self, x, masks=None):
        """
        :param x: input image/video
        :param masks: indices of patch tokens to mask (remove)
        """
        if masks is not None and not isinstance(masks, list):
            masks = [masks]

        # Tokenize input
        # Image (B, H, W, C)
        if x.ndim == 4:
            _, H, W, _ = x.shape
            T = 1
        # Video (B, T, H, W, C)
        elif x.ndim == 5:
            _, T, H, W, _ = x.shape
            T = T // self.tubelet_size
        H_patches = H // self.patch_size
        W_patches = W // self.patch_size
        if not self.handle_nonsquare_inputs:
            T = H_patches = W_patches = None

        if not self.use_rope:
            pos_embed = self.interpolate_pos_encoding(x, self.pos_embed)
            x = self.patch_embed(x)
            x = x + pos_embed
        else:
            x = self.patch_embed(x)

        # Mask away unwanted tokens (if masks provided)
        if masks is not None:
            x = apply_masks(x, masks)
            masks = mx.concatenate(masks, axis=0)

        # Forward prop
        outs = []
        for i, blk in enumerate(self.blocks):
            x = blk(x, mask=masks, attn_mask=None, T=T, H_patches=H_patches, W_patches=W_patches)
            if self.out_layers is not None and i in self.out_layers:
                outs.append(self.norm(x))

        if self.out_layers is not None:
            return outs

        if self.norm is not None:
            x = self.norm(x)

        return x

    def interpolate_pos_encoding(self, x, pos_embed):
        _, N, dim = pos_embed.shape

        if self.is_video:
            # If pos_embed already correct size, just return (B, T, H, W, C)
            _, T, H, W, _ = x.shape
            if H == self.img_height and W == self.img_width and T == self.num_frames:
                return pos_embed

            # Just chop off last N tokens of positional embedding
            elif H == self.img_height and W == self.img_width and T < self.num_frames:
                new_N = int((T // self.tubelet_size) * (H // self.patch_size) * (W // self.patch_size))
                return pos_embed[:, :new_N, :]

            # Convert depth, height, width of input to be measured in patches
            T = T // self.tubelet_size
            H = H // self.patch_size
            W = W // self.patch_size

            # Compute the initialized shape of the positional embedding
            N_t = self.num_frames // self.tubelet_size
            N_h = self.img_height // self.patch_size
            N_w = self.img_width // self.patch_size
            assert N_h * N_w * N_t == N, "Positional embedding initialized incorrectly"

            # Compute scale factor for spatio-temporal interpolation
            scale_factor = (T / N_t, H / N_h, W / N_w)

            # Reshape for interpolation: (1, N_t, N_h, N_w, dim) -> (1, N_t, N_h, N_w, dim)
            # MLX Upsample expects (batch, spatial_dims..., features)
            pos_embed_reshaped = pos_embed.reshape(1, N_t, N_h, N_w, dim)
            
            # Use MLX Upsample for trilinear interpolation
            # Note: Upsample uses scale_factor for all spatial dimensions
            upsampler = nn.Upsample(scale_factor=scale_factor, mode='linear', align_corners=False)
            pos_embed_interpolated = upsampler(pos_embed_reshaped)
            
            # Reshape back to (1, T*H*W, dim)
            pos_embed = pos_embed_interpolated.reshape(1, -1, dim)

        else:
            # If pos_embed already correct size, just return
            _, _, H, W = x.shape
            if H == self.img_height and W == self.img_width:
                return pos_embed

            # Convert height, width of input to be measured in patches
            H = H // self.patch_size
            W = W // self.patch_size

            # Compute the initialized shape of the positional embedding
            N_h = self.img_height // self.patch_size
            N_w = self.img_width // self.patch_size
            assert N_h * N_w == N, "Positional embedding initialized incorrectly"

            # Compute scale factor
            scale_factor = (H / N_h, W / N_w)
            
            # Reshape for interpolation: (1, N_h, N_w, dim)
            pos_embed_reshaped = pos_embed.reshape(1, N_h, N_w, dim)
            
            # Use MLX Upsample for bilinear interpolation (linear mode for 2D)
            upsampler = nn.Upsample(scale_factor=scale_factor, mode='linear', align_corners=False)
            pos_embed_interpolated = upsampler(pos_embed_reshaped)
            
            # Reshape back to (1, H*W, dim)
            pos_embed = pos_embed_interpolated.reshape(1, -1, dim)

        return pos_embed
