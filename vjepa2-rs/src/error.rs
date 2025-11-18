//! Error types for V-JEPA 2

use thiserror::Error;

#[derive(Error, Debug)]
pub enum VjepaError {
    #[error("MLX error: {0}")]
    MlxError(String),

    #[error("Shape mismatch: expected {expected}, got {got}")]
    ShapeMismatch { expected: String, got: String },

    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),

    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, VjepaError>;
