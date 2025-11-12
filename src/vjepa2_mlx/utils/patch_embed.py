# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import mlx.core as mx
import mlx.nn as nn


class PatchEmbed(nn.Module):
    """
    Image to Patch Embedding for MLX
    """

    def __init__(self, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def __call__(self, x):
        # MLX expects NHWC format
        # Input: (B, C, H, W) -> transpose to (B, H, W, C)
        if x.ndim == 4 and x.shape[1] in [1, 3]:  # Likely NCHW format
            x = x.transpose(0, 2, 3, 1)
        B, H, W, C = x.shape
        # Apply convolution
        x = self.proj(x)  # (B, H', W', embed_dim)
        # Flatten: (B, H', W', embed_dim) -> (B, H'*W', embed_dim)
        x = x.reshape(B, -1, x.shape[-1])
        return x


class PatchEmbed3D(nn.Module):
    """
    Video to Patch Embedding for MLX
    """

    def __init__(
        self,
        patch_size=16,
        tubelet_size=2,
        in_chans=3,
        embed_dim=768,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size

        self.proj = nn.Conv3d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )

    def __call__(self, x, **kwargs):
        # MLX Conv3d expects input in (B, D, H, W, C) format
        # Input from notebook is (B, T, H, W, C) - already correct!
        B, T, H, W, C = x.shape
        
        # Apply 3D convolution: (B, T, H, W, C) -> (B, T', H', W', embed_dim)
        x = self.proj(x)
        
        # Flatten spatial and temporal dims: (B, T', H', W', embed_dim) -> (B, T'*H'*W', embed_dim)
        B, T_out, H_out, W_out, embed_dim = x.shape
        x = x.reshape(B, T_out * H_out * W_out, embed_dim)
        return x
