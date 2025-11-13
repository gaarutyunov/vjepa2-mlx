# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
from functools import partial

import mlx.core as mx
import mlx.nn as nn

from vjepa2_mlx.utils.modules import ACBlock


def trunc_normal_(arr, std=0.02):
    """Initialize array with truncated normal distribution"""
    shape = arr.shape
    tmp = mx.random.normal(shape) * std
    tmp = mx.clip(tmp, -2 * std, 2 * std)
    return tmp


class VisionTransformerPredictorAC(nn.Module):
    """Action Conditioned Vision Transformer Predictor for MLX"""

    def __init__(
        self,
        img_size=(224, 224),
        patch_size=16,
        num_frames=1,
        tubelet_size=2,
        embed_dim=768,
        predictor_embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        init_std=0.02,
        uniform_power=True,
        use_silu=False,
        wide_silu=True,
        is_frame_causal=True,
        use_rope=True,
        action_embed_dim=7,
        use_extrinsics=False,
        **kwargs
    ):
        super().__init__()
        self.is_frame_causal = is_frame_causal
        self.use_extrinsics = use_extrinsics

        # Map input to predictor dimension
        self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim, bias=True)
        self.action_encoder = nn.Linear(action_embed_dim, predictor_embed_dim, bias=True)
        self.state_encoder = nn.Linear(action_embed_dim, predictor_embed_dim, bias=True)
        self.extrinsics_encoder = nn.Linear(action_embed_dim - 1, predictor_embed_dim, bias=True)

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

        dpr = [float(x) for x in mx.linspace(0, drop_path_rate, depth)]

        # Position embedding
        self.uniform_power = uniform_power
        self.use_rope = use_rope

        # Attention Blocks
        self.predictor_blocks = [
            ACBlock(
                use_rope=use_rope,
                grid_size=self.grid_height,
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

    def _init_weights(self):
        """Initialize weights for MLX model"""
        # Initialize encoders
        self.predictor_embed.weight = trunc_normal_(self.predictor_embed.weight, std=self.init_std)
        self.action_encoder.weight = trunc_normal_(self.action_encoder.weight, std=self.init_std)
        self.state_encoder.weight = trunc_normal_(self.state_encoder.weight, std=self.init_std)
        
        if self.use_extrinsics:
            self.extrinsics_encoder.weight = trunc_normal_(self.extrinsics_encoder.weight, std=self.init_std)

        # Initialize blocks
        for block in self.predictor_blocks:
            for name, module in block.named_modules():
                if isinstance(module, nn.Linear):
                    module.weight = trunc_normal_(module.weight, std=self.init_std)
                    if module.bias is not None:
                        module.bias = mx.zeros_like(module.bias)

        # Initialize predictor_proj
        self.predictor_proj.weight = trunc_normal_(self.predictor_proj.weight, std=self.init_std)

    def _rescale_blocks(self):
        def rescale(param, layer_id):
            return param / math.sqrt(2.0 * layer_id)

        for layer_id, layer in enumerate(self.predictor_blocks):
            layer.attn.proj.weight = rescale(layer.attn.proj.weight, layer_id + 1)
            layer.mlp.fc2.weight = rescale(layer.mlp.fc2.weight, layer_id + 1)

    def __call__(
        self,
        x,
        actions,
        states,
        extrinsics=None,
        attn_mask=None,
    ):
        """
        :param x: context tokens (B, N, D) where N = T*H*W
        :param actions: action sequence (B, T-1, action_dim)
        :param states: state sequence (B, T, state_dim)
        :param extrinsics: camera extrinsics (B, T, extrinsic_dim-1) 
        :param attn_mask: attention mask for causal masking
        """
        # Map tokens to predictor dimensions
        x = self.predictor_embed(x)
        B, N_ctxt, D = x.shape
        T = N_ctxt // (self.grid_height * self.grid_width)

        # Interleave action and state tokens with frame tokens
        # Reshape x to [B, T, H*W, D]
        x = mx.reshape(x, (B, T, self.grid_height * self.grid_width, D))
        
        # Encode states and actions (these are required)
        s = mx.expand_dims(self.state_encoder(states), axis=2)  # [B, T, 1, D]
        a = mx.expand_dims(self.action_encoder(actions), axis=2)  # [B, T-1, 1, D]
        
        # Pad actions to match temporal dimension
        a_pad = mx.zeros((B, 1, 1, D))
        a = mx.concatenate([a, a_pad], axis=1)  # [B, T, 1, D]
        
        if self.use_extrinsics and extrinsics is not None:
            e = mx.expand_dims(self.extrinsics_encoder(extrinsics), axis=2)  # [B, T, 1, D]
            # Concatenate: action, state, extrinsics, frame tokens
            x = mx.concatenate([a, s, e, x], axis=2)  # [B, T, 3+H*W, D]
        else:
            # Concatenate: action, state, frame tokens
            x = mx.concatenate([a, s, x], axis=2)  # [B, T, 2+H*W, D]
        
        # Flatten temporal and token dimensions: [B, T*(cond_tokens+H*W), D]
        x = mx.reshape(x, (B, -1, D))

        cond_tokens = 3 if self.use_extrinsics else 2

        # Forward through predictor blocks
        for blk in self.predictor_blocks:
            x = blk(
                x,
                mask=None,
                attn_mask=attn_mask,
                T=T,
                H=self.grid_height,
                W=self.grid_width,
                action_tokens=cond_tokens,
            )

        # Split out action/state tokens and keep only frame tokens
        # Reshape to [B, T, cond_tokens+H*W, D]
        x = mx.reshape(x, (B, T, cond_tokens + self.grid_height * self.grid_width, D))
        # Extract only frame tokens: [B, T, H*W, D]
        x = x[:, :, cond_tokens:, :]
        # Flatten back: [B, T*H*W, D]
        x = mx.reshape(x, (B, -1, D))

        x = self.predictor_norm(x)
        x = self.predictor_proj(x)

        return x
