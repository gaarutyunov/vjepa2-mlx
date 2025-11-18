# V-JEPA 2 Rust Port

This directory contains a Rust implementation of the V-JEPA 2 model using [mlx-rs](https://github.com/oxideai/mlx-rs), Rust bindings for Apple's MLX framework.

## ⚠️ Important: Apple Silicon Requirement

**MLX and mlx-rs are designed specifically for Apple Silicon (M1/M2/M3) on macOS.** This implementation will only compile and run on:
- macOS with Apple Silicon (M1, M2, M3, or newer)
- Systems with Metal and Accelerate frameworks available

The code will **not** compile on Linux or Intel-based systems due to MLX's dependency on Apple-specific hardware acceleration.

## Project Structure

```
vjepa2-rs/
├── src/
│   ├── lib.rs                    # Main library entry point
│   ├── error.rs                  # Error types and Result alias
│   ├── modules.rs                # Core transformer modules
│   │   ├── MLP                   # Multi-layer perceptron
│   │   ├── SwiGLUFFN             # Swish-gated FFN
│   │   ├── Attention             # Standard multi-head attention
│   │   ├── RopeAttention         # RoPE attention for videos
│   │   └── Block                 # Transformer block
│   ├── patch_embed.rs            # Patch embedding layers
│   │   ├── PatchEmbed            # 2D patch embedding (images)
│   │   └── PatchEmbed3D          # 3D patch embedding (videos)
│   ├── pos_embs.rs               # Positional embedding utilities
│   ├── vision_transformer.rs     # Vision transformer model
│   └── predictor.rs              # (TODO) Predictor models
├── tests/
│   └── python_comparison.rs      # Python-Rust comparison tests
├── Cargo.toml                    # Rust package manifest
└── README.md                     # This file
```

## Implementation Status

### ✅ Completed Components

1. **Core Modules** (`src/modules.rs`)
   - ✅ `Mlp`: Standard MLP with GELU/SiLU activation
   - ✅ `SwiGluFfn`: Swish-Gated Linear Unit FFN
   - ✅ `Attention`: Standard multi-head self-attention
   - ✅ `RopeAttention`: Rotary Position Embedding attention for 3D video inputs
   - ✅ `Block`: Complete transformer block with residual connections
   - ✅ `rotate_queries_or_keys`: RoPE rotation function

2. **Patch Embedding** (`src/patch_embed.rs`)
   - ✅ `PatchEmbed`: 2D Conv-based patch embedding for images
   - ✅ `PatchEmbed3D`: 3D Conv-based patch embedding for videos

3. **Positional Embeddings** (`src/pos_embs.rs`)
   - ✅ `get_1d_sincos_pos_embed`: 1D sinusoidal positional embeddings
   - ✅ `get_2d_sincos_pos_embed`: 2D sinusoidal positional embeddings

4. **Vision Transformer** (`src/vision_transformer.rs`)
   - ✅ `VisionTransformer`: Basic structure with patch embedding and transformer blocks

### 🚧 TODO Components

1. **Predictor Models**
   - ⏳ `VisionTransformerPredictor`: Predictor network for masked token prediction
   - ⏳ `VisionTransformerPredictorAC`: Action-conditioned predictor
   - ⏳ `AttentivePooler`: Attention-based pooling
   - ⏳ `AttentiveClassifier`: Classifier head

2. **Testing**
   - ⏳ Component-level tests comparing Python and Rust outputs
   - ⏳ Integration tests for full model forward pass
   - ⏳ Numerical accuracy tests (MAE, cosine similarity)

3. **Weight Loading**
   - ⏳ SafeTensors weight loading from Python checkpoints
   - ⏳ Weight conversion utilities

## Key Design Decisions

### RoPE (Rotary Position Embeddings)

The RoPE implementation replicates a specific behavior from the original PyTorch implementation:

```rust
// NOTE: This replicates the bug in the original implementation where frequencies are
// duplicated across the vector pair. The correct implementation would use repeat_interleave.
// However, we must match the pretrained weights which were trained with this bug.
let emb_sin = ops::tile(&emb_sin, &[1, 1, 1, 2]);
let emb_cos = ops::tile(&emb_cos, &[1, 1, 1, 2]);
```

This ensures compatibility with pre-trained weights from the Python implementation.

### 3D Position Separation

For video inputs, positions are separated into three components:
- **Depth/Time**: Frame index in the video
- **Height**: Vertical position within a frame
- **Width**: Horizontal position within a frame

Each component gets its own rotary embedding, allowing the model to handle variable-length videos effectively.

### LayerNorm Epsilon

All LayerNorm layers use `eps=1e-6` to match the PyTorch implementation exactly:

```rust
let norm = nn::LayerNormBuilder::new(dim as i32)
    .eps(1e-6)  // Match PyTorch implementation
    .build()?;
```

## Building and Testing (macOS with Apple Silicon only)

### Prerequisites

```bash
# macOS with Apple Silicon required
# Install Rust if not already installed
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Ensure you have Xcode Command Line Tools
xcode-select --install
```

### Build

```bash
cd vjepa2-rs
cargo build --release
```

### Run Tests

```bash
# Run all tests
cargo test

# Run only Rust unit tests
cargo test --lib

# Run Python comparison tests (requires Python environment)
cargo test python_comparison
```

## Testing Strategy

### Component-Level Tests

Each component should have tests comparing Rust and Python outputs:

1. **Input**: Generate random tensors with known shapes
2. **Process**: Run through both Python and Rust implementations
3. **Compare**: Measure Mean Absolute Error (MAE) and cosine similarity
4. **Threshold**: Assert MAE < 1e-4 and cosine_similarity > 0.9999

Example test structure:

```rust
#[test]
fn test_mlp_equivalence() {
    // 1. Create Python MLP
    Python::with_gil(|py| {
        let mlp_py = create_python_mlp(py, 768, 3072);

        // 2. Create Rust MLP with same weights
        let mlp_rs = Mlp::new(768, Some(3072), None, false, 0.0)?;

        // 3. Generate random input
        let input = random_array(&[2, 16, 768]);

        // 4. Run both implementations
        let output_py = mlp_py.call1((input.clone(),))?;
        let output_rs = mlp_rs.forward(&input)?;

        // 5. Compare outputs
        assert_outputs_close(&output_py, &output_rs, 1e-4)?;
    });
}
```

### Integration Tests

Full model tests:

```rust
#[test]
fn test_vision_transformer_forward() {
    // Test complete forward pass matches Python implementation
}
```

## Python Comparison

The Python implementation is located in `../src/vjepa2_mlx/`. Key files for comparison:

- `utils/modules.py`: MLP, Attention, RoPEAttention, Block
- `utils/patch_embed.py`: PatchEmbed, PatchEmbed3D
- `utils/pos_embs.py`: Positional embedding functions
- `models/vision_transformer.py`: VisionTransformer model

## Contributing

When adding new components:

1. **Implement in Rust** following the Python reference
2. **Add tests** comparing Python and Rust outputs
3. **Document** any deviations or design decisions
4. **Verify numerics** ensure outputs match within tolerance

## Performance Considerations

MLX is optimized for Apple Silicon with:
- Lazy evaluation
- Unified memory model (no CPU-GPU copies)
- Metal GPU acceleration
- Accelerate framework BLAS operations

The Rust implementation should maintain these benefits through mlx-rs.

## References

- [MLX Framework](https://github.com/ml-explore/mlx)
- [mlx-rs Rust Bindings](https://github.com/oxideai/mlx-rs)
- [V-JEPA Paper](https://arxiv.org/abs/2301.08243)
- [Original PyTorch Implementation](https://github.com/facebookresearch/jepa)

## License

This implementation follows the same license as the parent V-JEPA 2 MLX project (MIT License).
