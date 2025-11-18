//! V-JEPA 2 Rust Implementation using MLX
//!
//! This is a Rust port of the V-JEPA 2 model using mlx-rs for Apple Silicon.

pub mod error;
pub mod modules;
pub mod patch_embed;
pub mod pos_embs;
pub mod vision_transformer;

pub use error::{Result, VjepaError};
