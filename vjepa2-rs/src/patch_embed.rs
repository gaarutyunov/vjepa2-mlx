//! Patch embedding layers for V-JEPA 2

use mlx_rs::{nn, Array};
use crate::error::{Result, VjepaError};

/// 2D Patch Embedding using Conv2d
pub struct PatchEmbed {
    proj: nn::Conv2d,
    patch_size: usize,
}

impl PatchEmbed {
    pub fn new(
        img_size: usize,
        patch_size: usize,
        in_chans: usize,
        embed_dim: usize,
    ) -> Result<Self> {
        let proj = nn::Conv2dBuilder::new(
            in_chans as i32,
            embed_dim as i32,
            patch_size as i32,
        )
        .stride(patch_size as i32)
        .build()
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        Ok(Self { proj, patch_size })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        // x: (B, C, H, W) -> (B, embed_dim, H/patch_size, W/patch_size)
        let x = self
            .proj
            .forward(x)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Flatten spatial dimensions: (B, embed_dim, H', W') -> (B, H'*W', embed_dim)
        let shape = x.shape();
        let (b, c, h, w) = (shape[0], shape[1], shape[2], shape[3]);

        x.transpose_axes(&[0, 2, 3, 1])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?
            .reshape(&[b as i32, (h * w) as i32, c as i32])
            .map_err(|e| VjepaError::MlxError(e.to_string()))
            .map_err(Into::into)
    }
}

/// 3D Patch Embedding using Conv3d for videos
pub struct PatchEmbed3D {
    proj: nn::Conv3d,
    patch_size: (usize, usize, usize),  // (T, H, W) - tubelet size
}

impl PatchEmbed3D {
    pub fn new(
        img_size: usize,
        patch_size: usize,
        tubelet_size: usize,
        in_chans: usize,
        embed_dim: usize,
    ) -> Result<Self> {
        let proj = nn::Conv3dBuilder::new(
            in_chans as i32,
            embed_dim as i32,
            &[tubelet_size as i32, patch_size as i32, patch_size as i32],
        )
        .stride(&[tubelet_size as i32, patch_size as i32, patch_size as i32])
        .build()
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        Ok(Self {
            proj,
            patch_size: (tubelet_size, patch_size, patch_size),
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        // x: (B, C, T, H, W) -> (B, embed_dim, T', H', W')
        let x = self
            .proj
            .forward(x)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Flatten spatiotemporal dimensions: (B, embed_dim, T', H', W') -> (B, T'*H'*W', embed_dim)
        let shape = x.shape();
        let (b, c, t, h, w) = (shape[0], shape[1], shape[2], shape[3], shape[4]);

        x.transpose_axes(&[0, 2, 3, 4, 1])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?
            .reshape(&[b as i32, (t * h * w) as i32, c as i32])
            .map_err(|e| VjepaError::MlxError(e.to_string()))
            .map_err(Into::into)
    }
}
