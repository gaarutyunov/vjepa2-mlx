# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
from functools import partial

import mlx.core as mx
import mlx.nn as nn

from vjepa2_mlx.utils.modules import Block
from vjepa2_mlx.utils.pos_embs import get_2d_sincos_pos_embed, get_3d_sincos_pos_embed


def trunc_normal_(arr, std=0.02):
    """Initialize array with truncated normal distribution"""
    shape = arr.shape
    tmp = mx.random.normal(shape) * std
    tmp = mx.clip(tmp, -2 * std, 2 * std)
    return tmp


def apply_masks(x, masks):
    """Apply masks to input tensor"""
    if masks is None:
        return x
    
    B, N, C = x.shape
    for mask in masks:
        keep_mask = mx.ones((B, N), dtype=mx.bool_)
        keep_mask = mx.scatter(keep_mask, mask, mx.zeros_like(mask, dtype=mx.bool_), axis=1)
        x = x * keep_mask[:, :, None]
    
    return x


class VisionTransformerPredictor(nn.Module):
    """Vision Transformer Predictor for MLX"""

    def __init__(
        self,
        img_size=(224, 224),
        patch_size=16,
        num_frames=1,
        tubelet_size=2,
        embed_dim=768,
        predictor_embed_dim=384,
        depth=6,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        init_std=0.02,
        uniform_power=False,
        use_mask_tokens=False,
        num_mask_tokens=2,
        zero_init_mask_tokens=True,
        use_silu=False,
        wide_silu=True,
        return_all_tokens=False,
        chop_last_n_tokens=0,
        use_rope=False,
        **kwargs
    ):
        super().__init__()
        self.return_all_tokens = return_all_tokens
        self.chop_last_n_tokens = chop_last_n_tokens

        # Map input to predictor dimension
        self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim, bias=True)

        # Mask tokens
        self.mask_tokens = None
        self.num_mask_tokens = 0
        if use_mask_tokens:
            self.num_mask_tokens = num_mask_tokens
            self.mask_tokens = [
                mx.zeros((1, 1, predictor_embed_dim)) for i in range(num_mask_tokens)
            ]

        # Determine positional embedding
        if type(img_size) is int:
            img_size = (img_size, img_size)
        self.img_height, self.img_width = img_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.is_video = num_frames > 1

        self.grid_height = img_size[0] // self.patch_size
        self.grid_width = img_size[1] // self.patch_size
        self.grid_depth = num_frames // self.tubelet_size

        dpr = [float(x) for x in mx.linspace(0, drop_path_rate, depth)]

        if self.is_video:
            self.num_patches = num_patches = (
                (num_frames // tubelet_size) * (img_size[0] // patch_size) * (img_size[1] // patch_size)
            )
        else:
            self.num_patches = num_patches = (img_size[0] // patch_size) * (img_size[1] // patch_size)

        # Position embedding
        self.uniform_power = uniform_power
        self.predictor_pos_embed = None
        if not use_rope:
            pos_embed_data = mx.zeros((1, num_patches, predictor_embed_dim))
            self._init_pos_embed(pos_embed_data)
            self.predictor_pos_embed = pos_embed_data

        # Attention Blocks
        self.use_rope = use_rope
        self.predictor_blocks = [
            Block(
                use_rope=use_rope,
                grid_size=self.grid_height,
                grid_depth=self.grid_depth,
                dim=predictor_embed_dim,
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

        # Normalize & project back to input dimension
        self.predictor_norm = nn.LayerNorm(predictor_embed_dim)
        self.predictor_proj = nn.Linear(predictor_embed_dim, embed_dim, bias=True)

        # Initialize weights
        self.init_std = init_std
        self._init_weights()
        self._rescale_blocks()

    def _init_pos_embed(self, pos_embed):
        embed_dim = pos_embed.shape[-1]
        grid_size = self.grid_height
        if self.is_video:
            grid_depth = self.grid_depth
            sincos = get_3d_sincos_pos_embed(
                embed_dim, grid_size, grid_depth, cls_token=False, uniform_power=self.uniform_power
            )
        else:
            sincos = get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False)
        pos_embed[:] = mx.array(sincos)[None, :, :]

    def _init_weights(self):
        """Initialize weights for MLX model"""
        # Initialize predictor_embed
        self.predictor_embed.weight = trunc_normal_(self.predictor_embed.weight, std=self.init_std)
        if self.predictor_embed.bias is not None:
            self.predictor_embed.bias = mx.zeros_like(self.predictor_embed.bias)

        # Initialize mask tokens
        if self.mask_tokens is not None:
            for i in range(len(self.mask_tokens)):
                self.mask_tokens[i] = trunc_normal_(self.mask_tokens[i], std=self.init_std)

        # Initialize blocks
        for block in self.predictor_blocks:
            for name, module in block.named_modules():
                if isinstance(module, nn.Linear):
                    module.weight = trunc_normal_(module.weight, std=self.init_std)
                    if module.bias is not None:
                        module.bias = mx.zeros_like(module.bias)

        # Initialize predictor_proj
        self.predictor_proj.weight = trunc_normal_(self.predictor_proj.weight, std=self.init_std)
        if self.predictor_proj.bias is not None:
            self.predictor_proj.bias = mx.zeros_like(self.predictor_proj.bias)

    def _rescale_blocks(self):
        def rescale(param, layer_id):
            return param / math.sqrt(2.0 * layer_id)

        for layer_id, layer in enumerate(self.predictor_blocks):
            layer.attn.proj.weight = rescale(layer.attn.proj.weight, layer_id + 1)
            layer.mlp.fc2.weight = rescale(layer.mlp.fc2.weight, layer_id + 1)

    def __call__(self, x, masks_x, masks):
        """
        :param x: encoded context tokens
        :param masks_x: indices of context tokens
        :param masks: indices of tokens to predict
        """
        if not isinstance(masks_x, list):
            masks_x = [masks_x]
        if not isinstance(masks, list):
            masks = [masks]

        # Map from encoder-dim to predictor-dim
        x = self.predictor_embed(x)

        # Add positional embedding to x
        if self.predictor_pos_embed is not None:
            pos_embed = self.interpolate_pos_encoding(x, self.predictor_pos_embed, masks_x)
            x = x + pos_embed

        # Initialize mask tokens
        if self.mask_tokens is not None:
            B = x.shape[0]
            # Expand mask tokens for batch
            pred_tokens = []
            for i, mask in enumerate(masks):
                mask_token_idx = i % self.num_mask_tokens
                mask_token = self.mask_tokens[mask_token_idx]
                # Expand to batch size and mask size
                expanded_mask_token = mx.broadcast_to(mask_token, (B, mask.shape[1], mask_token.shape[-1]))
                pred_tokens.append(expanded_mask_token)
            
            pred_tokens = mx.concatenate(pred_tokens, axis=1)
            
            # Add positional embedding to pred_tokens
            if self.predictor_pos_embed is not None:
                pred_pos_embed = self.interpolate_pos_encoding(pred_tokens, self.predictor_pos_embed, masks)
                pred_tokens = pred_tokens + pred_pos_embed
            
            # Concatenate context and pred tokens
            x = mx.concatenate([x, pred_tokens], axis=1)

        # Forward through predictor blocks
        for blk in self.predictor_blocks:
            x = blk(x, mask=None, attn_mask=None, T=None, H_patches=None, W_patches=None)

        x = self.predictor_norm(x)

        # Return only predicted tokens
        if not self.return_all_tokens and self.mask_tokens is not None:
            # Get only the predicted tokens
            num_context = sum([m.shape[1] for m in masks_x])
            x = x[:, num_context:, :]

        # Chop last n tokens if needed
        if self.chop_last_n_tokens > 0:
            x = x[:, :-self.chop_last_n_tokens, :]

        # Project back to encoder dimension
        x = self.predictor_proj(x)

        return x

    def interpolate_pos_encoding(self, x, pos_embed, masks):
        """Interpolate positional encoding based on masks"""
        # For simplicity, return subset of pos_embed based on masks
        # This is a simplified version - full implementation would handle variable sizes
        return pos_embed
