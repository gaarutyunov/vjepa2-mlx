//! Positional embedding utilities for V-JEPA 2

use mlx_rs::{ops, Array};
use crate::error::{Result, VjepaError};
use std::f32::consts::PI;

/// Generate 1D sinusoidal position embeddings
pub fn get_1d_sincos_pos_embed(embed_dim: usize, length: usize) -> Result<Array> {
    let omega = Array::from_iter(
        (0..embed_dim / 2).map(|i| 1.0 / 10000_f32.powf(2.0 * i as f32 / embed_dim as f32)),
        &[(embed_dim / 2) as i32],
    )
    .map_err(|e| VjepaError::MlxError(e.to_string()))?;

    let pos = Array::from_iter(0..length, &[length as i32])
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;

    // out = pos[:, None] * omega[None, :]
    let pos_expanded = pos
        .reshape(&[length as i32, 1])
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;
    let omega_expanded = omega
        .reshape(&[1, (embed_dim / 2) as i32])
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;

    let out = ops::multiply(&pos_expanded, &omega_expanded)
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;

    let emb_sin = ops::sin(&out).map_err(|e| VjepaError::MlxError(e.to_string()))?;
    let emb_cos = ops::cos(&out).map_err(|e| VjepaError::MlxError(e.to_string()))?;

    // Concatenate sin and cos
    ops::concatenate(&[emb_sin, emb_cos], 1)
        .map_err(|e| VjepaError::MlxError(e.to_string()))
        .map_err(Into::into)
}

/// Generate 2D sinusoidal position embeddings (for spatial dimensions)
pub fn get_2d_sincos_pos_embed(embed_dim: usize, grid_size: usize) -> Result<Array> {
    let grid_h = grid_size;
    let grid_w = grid_size;

    // Generate grid coordinates
    let mut grid_coords = Vec::new();
    for h in 0..grid_h {
        for w in 0..grid_w {
            grid_coords.push(h as f32);
            grid_coords.push(w as f32);
        }
    }

    let grid = Array::from_slice(&grid_coords, &[(grid_h * grid_w) as i32, 2])
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;

    // Get embeddings for each dimension
    let emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim / 2, &grid, 0)?;
    let emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim / 2, &grid, 1)?;

    // Concatenate
    ops::concatenate(&[emb_h, emb_w], 1)
        .map_err(|e| VjepaError::MlxError(e.to_string()))
        .map_err(Into::into)
}

fn get_1d_sincos_pos_embed_from_grid(embed_dim: usize, grid: &Array, dim: usize) -> Result<Array> {
    let omega = Array::from_iter(
        (0..embed_dim / 2).map(|i| 1.0 / 10000_f32.powf(2.0 * i as f32 / embed_dim as f32)),
        &[(embed_dim / 2) as i32],
    )
    .map_err(|e| VjepaError::MlxError(e.to_string()))?;

    let pos = ops::index_axis(grid, 1, dim as i32)
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;

    let pos_expanded = pos
        .reshape(&[pos.shape()[0] as i32, 1])
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;
    let omega_expanded = omega
        .reshape(&[1, (embed_dim / 2) as i32])
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;

    let out = ops::multiply(&pos_expanded, &omega_expanded)
        .map_err(|e| VjepaError::MlxError(e.to_string()))?;

    let emb_sin = ops::sin(&out).map_err(|e| VjepaError::MlxError(e.to_string()))?;
    let emb_cos = ops::cos(&out).map_err(|e| VjepaError::MlxError(e.to_string()))?;

    ops::concatenate(&[emb_sin, emb_cos], 1)
        .map_err(|e| VjepaError::MlxError(e.to_string()))
        .map_err(Into::into)
}
