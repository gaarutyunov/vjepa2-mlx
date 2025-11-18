//! Core neural network modules for V-JEPA 2

use mlx_rs::{
    array,
    error::Exception,
    module::{Module, Param},
    nn::{self, Linear},
    ops,
    prelude::*,
    Array,
};

use crate::error::{Result, VjepaError};

/// Rotate queries or keys for RoPE (Rotary Position Embeddings)
///
/// Apply rotary position embeddings to queries or keys.
/// x: (B, num_heads, N, D)
/// pos: (..., N) position indices
pub fn rotate_queries_or_keys(x: &Array, pos: &Array) -> Result<Array> {
    let shape = x.shape();
    let (b, num_heads, n, d) = (shape[0], shape[1], shape[2], shape[3]);

    if d % 2 != 0 {
        return Err(VjepaError::InvalidParameter(
            "Embedding dimension must be a multiple of 2 for block matrix rotation".to_string(),
        ));
    }

    // Compute angle for each position
    let omega = Array::from_iter(0..(d / 2), &[d / 2])
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;
    let omega = ops::divide(&omega, &Array::from_float(d as f32 / 2.0))
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;
    let omega = ops::power(&Array::from_float(10000.0), &omega)
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;
    let omega = ops::divide(&Array::from_float(1.0), &omega)
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;

    // Expand pos to match batch and num_heads
    let pos_expanded = if pos.ndim() == 1 {
        pos.reshape(&[1, 1, n as i32, 1])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?
    } else if pos.ndim() == 3 {
        pos.reshape(&[b as i32, num_heads as i32, n as i32, 1])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?
    } else {
        pos.clone()
    };

    // freq = pos * omega with broadcasting
    let freq = ops::multiply(&pos_expanded, &omega)
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;

    // Build rotation matrix and apply
    let emb_sin = ops::sin(&freq).map_err(|e| VjepaError::MlxError(e.to_string()))?;
    let emb_cos = ops::cos(&freq).map_err(|e| VjepaError::MlxError(e.to_string()))?;

    // Duplicate frequencies to match PyTorch's buggy but pretrained behavior
    // NOTE: This replicates the bug in the original implementation
    let emb_sin = ops::tile(&emb_sin, &[1, 1, 1, 2])
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;
    let emb_cos = ops::tile(&emb_cos, &[1, 1, 1, 2])
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;

    // Reshape x for rotation
    let mut new_shape = shape.to_vec();
    new_shape[3] = d / 2;
    new_shape.push(2);
    let y = x
        .reshape(&new_shape.iter().map(|&x| x as i32).collect::<Vec<_>>())
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;

    let y1 = ops::index_axis(&y, -1, 0).map_err(|e| VjepaError::MlxError(e.to_string()))?;
    let y2 = ops::index_axis(&y, -1, 1).map_err(|e| VjepaError::MlxError(e.to_string()))?;

    // Create rotated version: [-y2, y1]
    let neg_y2 = ops::negative(&y2).map_err(|e| VjepaError::MlxError(e.to_string()))?;
    let y_rot_parts = vec![neg_y2, y1];
    let y_rot = ops::stack(&y_rot_parts, -1)
        .map_err(|e| VjepaError::MlxError(e.to_string()))?
        .reshape(&shape.iter().map(|&x| x as i32).collect::<Vec<_>>())
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;

    // Final rotation: (x * emb_cos) + (y_rot * emb_sin)
    let term1 = ops::multiply(x, &emb_cos).map_err(|e| VjepaError::MlxError(e.to_string()))?;
    let term2 =
        ops::multiply(&y_rot, &emb_sin).map_err(|e| VjepaError::MlxError(e.to_string()))?;
    let result = ops::add(&term1, &term2).map_err(|e| VjepaError::MlxError(e.to_string()))?;

    Ok(result)
}

/// MLP (Multi-Layer Perceptron) module
pub struct Mlp {
    fc1: Linear,
    fc2: Linear,
    use_silu: bool,
    drop: f32,
    training: bool,
}

impl Mlp {
    pub fn new(
        in_features: usize,
        hidden_features: Option<usize>,
        out_features: Option<usize>,
        use_silu: bool,
        drop: f32,
    ) -> Result<Self> {
        let out_features = out_features.unwrap_or(in_features);
        let hidden_features = hidden_features.unwrap_or(in_features);

        let fc1 = nn::LinearBuilder::new(in_features as i32, hidden_features as i32)
            .build()
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        let fc2 = nn::LinearBuilder::new(hidden_features as i32, out_features as i32)
            .build()
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        Ok(Self {
            fc1,
            fc2,
            use_silu,
            drop,
            training: false,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let mut x = self
            .fc1
            .forward(x)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Apply activation
        x = if self.use_silu {
            nn::silu(&x)
        } else {
            nn::gelu(&x)
        };

        // Apply dropout during training
        if self.drop > 0.0 && self.training {
            let keep_prob = 1.0 - self.drop;
            let mask = ops::random::bernoulli(keep_prob, x.shape())
                .map_err(|e| VjepaError::MlxError(e.to_string()))?;
            x = ops::divide(
                &ops::multiply(&x, &mask).map_err(|e| VjepaError::MlxError(e.to_string()))?,
                &Array::from_float(keep_prob),
            )
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        }

        x = self
            .fc2
            .forward(&x)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Apply dropout again
        if self.drop > 0.0 && self.training {
            let keep_prob = 1.0 - self.drop;
            let mask = ops::random::bernoulli(keep_prob, x.shape())
                .map_err(|e| VjepaError::MlxError(e.to_string()))?;
            x = ops::divide(
                &ops::multiply(&x, &mask).map_err(|e| VjepaError::MlxError(e.to_string()))?,
                &Array::from_float(keep_prob),
            )
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        }

        Ok(x)
    }

    pub fn training_mode(&mut self, mode: bool) {
        self.training = mode;
    }
}

/// SwiGLU FFN (Swish-Gated Linear Unit Feed-Forward Network)
pub struct SwiGluFfn {
    fc1: Linear,
    fc2: Linear,
    fc3: Linear,
}

impl SwiGluFfn {
    pub fn new(
        in_features: usize,
        hidden_features: Option<usize>,
        out_features: Option<usize>,
        wide_silu: bool,
    ) -> Result<Self> {
        let out_features = out_features.unwrap_or(in_features);
        let hidden_features = hidden_features.unwrap_or(in_features);

        let swiglu_hidden_features = if wide_silu {
            let swiglu_hidden = (2 * hidden_features) / 3;
            let align_as = 8;
            ((swiglu_hidden + align_as - 1) / align_as) * align_as
        } else {
            hidden_features
        };

        let fc1 = nn::LinearBuilder::new(in_features as i32, swiglu_hidden_features as i32)
            .build()
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        let fc2 = nn::LinearBuilder::new(in_features as i32, swiglu_hidden_features as i32)
            .build()
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        let fc3 = nn::LinearBuilder::new(swiglu_hidden_features as i32, out_features as i32)
            .build()
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        Ok(Self { fc1, fc2, fc3 })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let x1 = self
            .fc1
            .forward(x)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        let x2 = self
            .fc2
            .forward(x)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        let hidden = ops::multiply(&nn::silu(&x1), &x2)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        self.fc3
            .forward(&hidden)
            .map_err(|e| VjepaError::MlxError(e.to_string()))
            .map_err(Into::into)
    }
}

/// Standard multi-head self-attention
pub struct Attention {
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    qkv: Linear,
    proj: Linear,
    attn_drop: f32,
    proj_drop_prob: f32,
    is_causal: bool,
    training: bool,
}

impl Attention {
    pub fn new(
        dim: usize,
        num_heads: usize,
        qkv_bias: bool,
        qk_scale: Option<f32>,
        attn_drop: f32,
        proj_drop: f32,
        is_causal: bool,
    ) -> Result<Self> {
        let head_dim = dim / num_heads;
        let scale = qk_scale.unwrap_or((head_dim as f32).powf(-0.5));

        let qkv = nn::LinearBuilder::new(dim as i32, (dim * 3) as i32)
            .bias(qkv_bias)
            .build()
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        let proj = nn::LinearBuilder::new(dim as i32, dim as i32)
            .build()
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        Ok(Self {
            num_heads,
            head_dim,
            scale,
            qkv,
            proj,
            attn_drop,
            proj_drop_prob: proj_drop,
            is_causal,
            training: false,
        })
    }

    pub fn forward(
        &self,
        x: &Array,
        _mask: Option<&Array>,
        attn_mask: Option<&Array>,
    ) -> Result<Array> {
        let shape = x.shape();
        let (b, n, c) = (shape[0], shape[1], shape[2]);

        // Compute QKV
        let qkv = self
            .qkv
            .forward(x)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        let qkv = qkv
            .reshape(&[b as i32, n as i32, 3, self.num_heads as i32, -1])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?
            .transpose_axes(&[0, 2, 3, 1, 4])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        let q = ops::index_axis(&qkv, 1, 0).map_err(|e| VjepaError::MlxError(e.to_string()))?;
        let k = ops::index_axis(&qkv, 1, 1).map_err(|e| VjepaError::MlxError(e.to_string()))?;
        let v = ops::index_axis(&qkv, 1, 2).map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Compute attention: attn = (q @ k.T) * scale
        let k_t = k
            .transpose_axes(&[0, 1, 3, 2])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        let mut attn = ops::matmul(&q, &k_t).map_err(|e| VjepaError::MlxError(e.to_string()))?;
        attn = ops::multiply(&attn, &Array::from_float(self.scale))
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Apply attention mask if provided
        if let Some(mask) = attn_mask {
            attn = ops::add(&attn, mask).map_err(|e| VjepaError::MlxError(e.to_string()))?;
        }

        // Apply causal mask if needed
        if self.is_causal {
            let causal_mask = ops::tril(&Array::ones::<f32>(&[n as i32, n as i32]).unwrap(), 0)
                .map_err(|e| VjepaError::MlxError(e.to_string()))?;
            let causal_mask = ops::where_cond(
                &ops::equal(&causal_mask, &Array::from_float(0.0))
                    .map_err(|e| VjepaError::MlxError(e.to_string()))?,
                &Array::from_float(-1e9),
                &Array::from_float(0.0),
            )
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;
            attn = ops::add(&attn, &causal_mask)
                .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        }

        // Softmax
        attn = ops::softmax(&attn, &[-1])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Apply dropout during training
        if self.attn_drop > 0.0 && self.training {
            let keep_prob = 1.0 - self.attn_drop;
            let mask = ops::random::bernoulli(keep_prob, attn.shape())
                .map_err(|e| VjepaError::MlxError(e.to_string()))?;
            attn = ops::divide(
                &ops::multiply(&attn, &mask).map_err(|e| VjepaError::MlxError(e.to_string()))?,
                &Array::from_float(keep_prob),
            )
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        }

        // Apply attention to values
        let mut x = ops::matmul(&attn, &v).map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Reshape back
        x = x
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?
            .reshape(&[b as i32, n as i32, c as i32])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Project
        x = self
            .proj
            .forward(&x)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Apply projection dropout
        if self.proj_drop_prob > 0.0 && self.training {
            let keep_prob = 1.0 - self.proj_drop_prob;
            let mask = ops::random::bernoulli(keep_prob, x.shape())
                .map_err(|e| VjepaError::MlxError(e.to_string()))?;
            x = ops::divide(
                &ops::multiply(&x, &mask).map_err(|e| VjepaError::MlxError(e.to_string()))?,
                &Array::from_float(keep_prob),
            )
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        }

        Ok(x)
    }

    pub fn training_mode(&mut self, mode: bool) {
        self.training = mode;
    }
}

/// RoPE (Rotary Position Embeddings) Attention
pub struct RopeAttention {
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    qkv: Linear,
    proj: Linear,
    attn_drop: f32,
    proj_drop_prob: f32,
    d_dim: usize,
    h_dim: usize,
    w_dim: usize,
    grid_size: usize,
    training: bool,
}

impl RopeAttention {
    pub fn new(
        dim: usize,
        num_heads: usize,
        qkv_bias: bool,
        qk_scale: Option<f32>,
        attn_drop: f32,
        proj_drop: f32,
        grid_size: usize,
    ) -> Result<Self> {
        let head_dim = dim / num_heads;
        let scale = qk_scale.unwrap_or((head_dim as f32).powf(-0.5));

        let qkv = nn::LinearBuilder::new(dim as i32, (dim * 3) as i32)
            .bias(qkv_bias)
            .build()
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        let proj = nn::LinearBuilder::new(dim as i32, dim as i32)
            .build()
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // RoPE dimensions - split head_dim into 3 parts for depth, height, width
        let d_dim = 2 * ((head_dim / 3) / 2);
        let h_dim = 2 * ((head_dim / 3) / 2);
        let w_dim = 2 * ((head_dim / 3) / 2);

        Ok(Self {
            num_heads,
            head_dim,
            scale,
            qkv,
            proj,
            attn_drop,
            proj_drop_prob: proj_drop,
            d_dim,
            h_dim,
            w_dim,
            grid_size,
            training: false,
        })
    }

    fn separate_positions(
        &self,
        ids: &Array,
        h_patches: Option<usize>,
        w_patches: Option<usize>,
    ) -> Result<(Array, Array, Array)> {
        let (tokens_per_frame, tokens_per_row) = if let (Some(h), Some(w)) = (h_patches, w_patches)
        {
            (h * w, w)
        } else {
            (self.grid_size * self.grid_size, self.grid_size)
        };

        // Simple implementation using basic arithmetic
        let tpf = Array::from_int(tokens_per_frame as i32);
        let tpr = Array::from_int(tokens_per_row as i32);

        // frame_ids = ids // tokens_per_frame
        let frame_ids = ops::floor_divide(ids, &tpf)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Compute ids within frame
        let frame_offset = ops::multiply(&frame_ids, &tpf)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        let ids_in_frame = ops::subtract(ids, &frame_offset)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // height_ids = ids_in_frame // tokens_per_row
        let height_ids = ops::floor_divide(&ids_in_frame, &tpr)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // width_ids = ids_in_frame - height_ids * tokens_per_row
        let height_offset = ops::multiply(&height_ids, &tpr)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        let width_ids = ops::subtract(&ids_in_frame, &height_offset)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        Ok((frame_ids, height_ids, width_ids))
    }

    pub fn forward(
        &self,
        x: &Array,
        mask: Option<&Array>,
        h_patches: Option<usize>,
        w_patches: Option<usize>,
    ) -> Result<Array> {
        let shape = x.shape();
        let (b, n, c) = (shape[0], shape[1], shape[2]);

        // Compute QKV
        let qkv = self
            .qkv
            .forward(x)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        let qkv = qkv
            .reshape(&[b as i32, n as i32, 3, self.num_heads as i32, -1])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?
            .transpose_axes(&[0, 2, 3, 1, 4])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        let q =
            ops::index_axis(&qkv, 1, 0).map_err(|e| VjepaError::MlxError(e.to_string()))?;
        let k =
            ops::index_axis(&qkv, 1, 1).map_err(|e| VjepaError::MlxError(e.to_string()))?;
        let v = ops::index_axis(&qkv, 1, 2).map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Get position embeddings
        let (d_mask, h_mask, w_mask) = if let Some(mask_ids) = mask {
            self.separate_positions(mask_ids, h_patches, w_patches)?
        } else {
            let mask_ids = Array::from_iter(0..n, &[n as i32])
                .map_err(|e| VjepaError::MlxError(e.to_string()))?;
            self.separate_positions(&mask_ids, h_patches, w_patches)?
        };

        // Apply RoPE rotations by slicing and concatenating
        let q_d = ops::slice(&q, &[
            (0, b as i32),
            (0, self.num_heads as i32),
            (0, n as i32),
            (0, self.d_dim as i32),
        ])
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        let qd = rotate_queries_or_keys(&q_d, &d_mask)?;

        let k_d = ops::slice(&k, &[
            (0, b as i32),
            (0, self.num_heads as i32),
            (0, n as i32),
            (0, self.d_dim as i32),
        ])
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        let kd = rotate_queries_or_keys(&k_d, &d_mask)?;

        let s = self.d_dim;
        let q_h = ops::slice(&q, &[
            (0, b as i32),
            (0, self.num_heads as i32),
            (0, n as i32),
            (s as i32, (s + self.h_dim) as i32),
        ])
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        let qh = rotate_queries_or_keys(&q_h, &h_mask)?;

        let k_h = ops::slice(&k, &[
            (0, b as i32),
            (0, self.num_heads as i32),
            (0, n as i32),
            (s as i32, (s + self.h_dim) as i32),
        ])
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        let kh = rotate_queries_or_keys(&k_h, &h_mask)?;

        let s = self.d_dim + self.h_dim;
        let q_w = ops::slice(&q, &[
            (0, b as i32),
            (0, self.num_heads as i32),
            (0, n as i32),
            (s as i32, (s + self.w_dim) as i32),
        ])
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        let qw = rotate_queries_or_keys(&q_w, &w_mask)?;

        let k_w = ops::slice(&k, &[
            (0, b as i32),
            (0, self.num_heads as i32),
            (0, n as i32),
            (s as i32, (s + self.w_dim) as i32),
        ])
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        let kw = rotate_queries_or_keys(&k_w, &w_mask)?;

        // Combine rotated dimensions
        let s = self.d_dim + self.h_dim + self.w_dim;
        let (q_final, k_final) = if s < self.head_dim {
            let qr = ops::slice(&q, &[
                (0, b as i32),
                (0, self.num_heads as i32),
                (0, n as i32),
                (s as i32, self.head_dim as i32),
            ])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;
            let kr = ops::slice(&k, &[
                (0, b as i32),
                (0, self.num_heads as i32),
                (0, n as i32),
                (s as i32, self.head_dim as i32),
            ])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;
            (
                ops::concatenate(&[qd, qh, qw, qr], -1)
                    .map_err(|e| VjepaError::MlxError(e.to_string()))?,
                ops::concatenate(&[kd, kh, kw, kr], -1)
                    .map_err(|e| VjepaError::MlxError(e.to_string()))?,
            )
        } else {
            (
                ops::concatenate(&[qd, qh, qw], -1)
                    .map_err(|e| VjepaError::MlxError(e.to_string()))?,
                ops::concatenate(&[kd, kh, kw], -1)
                    .map_err(|e| VjepaError::MlxError(e.to_string()))?,
            )
        };

        // Compute attention
        let k_t = k_final
            .transpose_axes(&[0, 1, 3, 2])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        let mut attn = ops::matmul(&q_final, &k_t)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        attn = ops::multiply(&attn, &Array::from_float(self.scale))
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        attn = ops::softmax(&attn, &[-1])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Apply dropout during training
        if self.attn_drop > 0.0 && self.training {
            let keep_prob = 1.0 - self.attn_drop;
            let dropout_mask = ops::random::bernoulli(keep_prob, attn.shape())
                .map_err(|e| VjepaError::MlxError(e.to_string()))?;
            attn = ops::divide(
                &ops::multiply(&attn, &dropout_mask)
                    .map_err(|e| VjepaError::MlxError(e.to_string()))?,
                &Array::from_float(keep_prob),
            )
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        }

        // Apply attention to values
        let mut x = ops::matmul(&attn, &v)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Reshape back
        x = x
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?
            .reshape(&[b as i32, n as i32, c as i32])
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Project
        x = self
            .proj
            .forward(&x)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // Apply projection dropout
        if self.proj_drop_prob > 0.0 && self.training {
            let keep_prob = 1.0 - self.proj_drop_prob;
            let dropout_mask = ops::random::bernoulli(keep_prob, x.shape())
                .map_err(|e| VjepaError::MlxError(e.to_string()))?;
            x = ops::divide(
                &ops::multiply(&x, &dropout_mask)
                    .map_err(|e| VjepaError::MlxError(e.to_string()))?,
                &Array::from_float(keep_prob),
            )
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;
        }

        Ok(x)
    }

    pub fn training_mode(&mut self, mode: bool) {
        self.training = mode;
    }
}

/// Transformer Block
pub struct Block {
    norm1: nn::LayerNorm,
    attn: AttentionType,
    norm2: nn::LayerNorm,
    mlp: MlpType,
    drop_path_prob: f32,
    training: bool,
}

enum AttentionType {
    Standard(Attention),
    Rope(RopeAttention),
}

enum MlpType {
    Standard(Mlp),
    SwiGlu(SwiGluFfn),
}

impl Block {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        num_heads: usize,
        mlp_ratio: f32,
        qkv_bias: bool,
        qk_scale: Option<f32>,
        drop: f32,
        attn_drop: f32,
        drop_path: f32,
        use_silu: bool,
        wide_silu: bool,
        grid_size: usize,
        use_rope: bool,
    ) -> Result<Self> {
        let norm1 = nn::LayerNormBuilder::new(dim as i32)
            .eps(1e-6)
            .build()
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        let attn = if use_rope {
            AttentionType::Rope(RopeAttention::new(
                dim,
                num_heads,
                qkv_bias,
                qk_scale,
                attn_drop,
                drop,
                grid_size,
            )?)
        } else {
            AttentionType::Standard(Attention::new(
                dim, num_heads, qkv_bias, qk_scale, attn_drop, drop, false,
            )?)
        };

        let norm2 = nn::LayerNormBuilder::new(dim as i32)
            .eps(1e-6)
            .build()
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        let mlp_hidden_dim = (dim as f32 * mlp_ratio) as usize;

        let mlp = if use_silu {
            MlpType::SwiGlu(SwiGluFfn::new(dim, Some(mlp_hidden_dim), None, wide_silu)?)
        } else {
            MlpType::Standard(Mlp::new(dim, Some(mlp_hidden_dim), None, use_silu, drop)?)
        };

        Ok(Self {
            norm1,
            attn,
            norm2,
            mlp,
            drop_path_prob: drop_path,
            training: false,
        })
    }

    fn drop_path(&self, x: &Array, drop_prob: f32) -> Result<Array> {
        if drop_prob == 0.0 || !self.training {
            return Ok(x.clone());
        }

        let keep_prob = 1.0 - drop_prob;
        let shape = x.shape();
        let mut mask_shape = vec![shape[0] as i32];
        for _ in 1..x.ndim() {
            mask_shape.push(1);
        }

        let random_tensor = ops::random::bernoulli(keep_prob, &mask_shape)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        ops::divide(
            &ops::multiply(x, &random_tensor)
                .map_err(|e| VjepaError::MlxError(e.to_string()))?,
            &Array::from_float(keep_prob),
        )
        .map_err(|e| VjepaError::MlxError(e.to_string()))
        .map_err(Into::into)
    }

    pub fn forward(
        &self,
        x: &Array,
        mask: Option<&Array>,
        attn_mask: Option<&Array>,
        h_patches: Option<usize>,
        w_patches: Option<usize>,
    ) -> Result<Array> {
        // Attention block with residual
        let y = self
            .norm1
            .forward(x)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        let y = match &self.attn {
            AttentionType::Rope(attn) => attn.forward(&y, mask, h_patches, w_patches)?,
            AttentionType::Standard(attn) => attn.forward(&y, mask, attn_mask)?,
        };

        let y = self.drop_path(&y, self.drop_path_prob)?;
        let x = ops::add(x, &y).map_err(|e| VjepaError::MlxError(e.to_string()))?;

        // MLP block with residual
        let y = self
            .norm2
            .forward(&x)
            .map_err(|e| VjepaError::MlxError(e.to_string()))?;

        let y = match &self.mlp {
            MlpType::SwiGlu(mlp) => mlp.forward(&y)?,
            MlpType::Standard(mlp) => mlp.forward(&y)?,
        };

        let y = self.drop_path(&y, self.drop_path_prob)?;
        let x = ops::add(&x, &y).map_err(|e| VjepaError::MlxError(e.to_string()))?;

        Ok(x)
    }

    pub fn training_mode(&mut self, mode: bool) {
        self.training = mode;
        match &mut self.attn {
            AttentionType::Rope(attn) => attn.training_mode(mode),
            AttentionType::Standard(attn) => attn.training_mode(mode),
        }
    }
}
