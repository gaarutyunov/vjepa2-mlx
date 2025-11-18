//! Vision Transformer model for V-JEPA 2

use mlx_rs::{nn, Array};
use crate::error::{Result, VjepaError};
use crate::modules::Block;
use crate::patch_embed::{PatchEmbed, PatchEmbed3D};

/// Vision Transformer for V-JEPA 2
pub struct VisionTransformer {
    patch_embed: PatchEmbedType,
    blocks: Vec<Block>,
    norm: nn::LayerNorm,
    embed_dim: usize,
}

enum PatchEmbedType {
    TwoD(PatchEmbed),
    ThreeD(PatchEmbed3D),
}

impl VisionTransformer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        img_size: usize,
        patch_size: usize,
        in_chans: usize,
        embed_dim: usize,
        depth: usize,
        num_heads: usize,
        mlp_ratio: f32,
        qkv_bias: bool,
        use_3d: bool,
        tubelet_size: usize,
    ) -> Result<Self> {
        let patch_embed = if use_3d {
            PatchEmbedType::ThreeD(PatchEmbed3D::new(
                img_size,
                patch_size,
                tubelet_size,
                in_chans,
                embed_dim,
            )?)
        } else {
            PatchEmbedType::TwoD(PatchEmbed::new(img_size, patch_size, in_chans, embed_dim)?)
        };

        let mut blocks = Vec::new();
        for _ in 0..depth {
            blocks.push(Block::new(
                embed_dim,
                num_heads,
                mlp_ratio,
                qkv_bias,
                None,
                0.0,
                0.0,
                0.0,
                false,
                false,
                img_size / patch_size,
                true, // use_rope
            )?);
        }

        let norm = nn::LayerNormBuilder::new(embed_dim as i32)
            .eps(1e-6)
            .build()
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        Ok(Self {
            patch_embed,
            blocks,
            norm,
            embed_dim,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        // Patch embedding
        let mut x = match &self.patch_embed {
            PatchEmbedType::TwoD(pe) => pe.forward(x)?,
            PatchEmbedType::ThreeD(pe) => pe.forward(x)?,
        };

        // Apply transformer blocks
        for block in &self.blocks {
            x = block.forward(&x, None, None, None, None)?;
        }

        // Final norm
        self.norm
            .forward(&x)
            .map_err(|e| VjepaError::MlxError(e.to_string()))
            .map_err(Into::into)
    }
}
