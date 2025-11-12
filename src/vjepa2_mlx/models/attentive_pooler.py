# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math

import mlx.core as mx
import mlx.nn as nn

from vjepa2_mlx.utils.modules import Block, CrossAttention, CrossAttentionBlock


def trunc_normal_(shape, std=0.02):
    """Initialize array with truncated normal distribution"""
    tmp = mx.random.normal(shape) * std
    # Truncate to [-2*std, 2*std]
    tmp = mx.clip(tmp, -2 * std, 2 * std)
    return tmp


class AttentivePooler(nn.Module):
    """Attentive Pooler for MLX"""

    def __init__(
        self,
        num_queries=1,
        embed_dim=768,
        num_heads=12,
        mlp_ratio=4.0,
        depth=1,
        init_std=0.02,
        qkv_bias=True,
        complete_block=True,
    ):
        super().__init__()
        self.query_tokens = trunc_normal_((1, num_queries, embed_dim), std=init_std)

        self.complete_block = complete_block
        if complete_block:
            self.cross_attention_block = CrossAttentionBlock(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias
            )
        else:
            self.cross_attention_block = CrossAttention(dim=embed_dim, num_heads=num_heads, qkv_bias=qkv_bias)

        # Use list for blocks
        if depth > 1:
            self.blocks = [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                )
                for i in range(depth - 1)
            ]
        else:
            self.blocks = []

        self.init_std = init_std

    def __call__(self, x):
        # Process through blocks if any
        for blk in self.blocks:
            x = blk(x)
        
        # Repeat query tokens for batch
        q = mx.broadcast_to(self.query_tokens, (x.shape[0], self.query_tokens.shape[1], self.query_tokens.shape[2]))
        q = self.cross_attention_block(q, x)
        return q


class AttentiveClassifier(nn.Module):
    """Attentive Classifier for MLX"""

    def __init__(
        self,
        embed_dim=768,
        num_heads=12,
        mlp_ratio=4.0,
        depth=1,
        init_std=0.02,
        qkv_bias=True,
        num_classes=1000,
        complete_block=True,
    ):
        super().__init__()
        self.pooler = AttentivePooler(
            num_queries=1,
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            depth=depth,
            init_std=init_std,
            qkv_bias=qkv_bias,
            complete_block=complete_block,
        )
        self.linear = nn.Linear(embed_dim, num_classes, bias=True)

    def __call__(self, x):
        x = self.pooler(x)  # (batch, 1, embed_dim)
        x = x[:, 0, :]  # (batch, embed_dim)
        x = self.linear(x)  # (batch, num_classes)
        return x
