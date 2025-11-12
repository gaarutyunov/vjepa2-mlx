"""Test RoPE implementation differences between PyTorch and MLX."""
import sys
import os
import torch
import mlx.core as mx
import numpy as np
import pytest
from pathlib import Path

# Add vjepa2 to path to import actual implementation
# First try Docker/CI path, then local development path
vjepa2_paths = [
    Path("/tmp/vjepa2"),  # Docker/CI
    Path(__file__).parent.parent.parent / "vjepa2" / "src",  # Local development
]

rotate_queries_or_keys_torch = None
for vjepa2_path in vjepa2_paths:
    if vjepa2_path.exists():
        sys.path.insert(0, str(vjepa2_path))
        try:
            from models.utils.modules import rotate_queries_or_keys as rotate_queries_or_keys_torch
            print(f"Imported rotate_queries_or_keys from {vjepa2_path}")
            break
        except ImportError:
            continue

if rotate_queries_or_keys_torch is None:
    pytest.skip("Could not import rotate_queries_or_keys from vjepa2")


def rotate_queries_or_keys_mlx(x, pos):
    """MLX implementation from vjepa2-mlx."""
    B, num_heads, N, D = x.shape
    assert D % 2 == 0, "Embedding dimension must be a multiple of 2 for block matrix rotation"

    # Compute angle for each position
    omega = mx.arange(D // 2, dtype=x.dtype)
    omega = omega / (D / 2.0)
    omega = 1.0 / (10000 ** omega)  # (D/2,)
    
    # Expand pos to match batch and num_heads
    if pos.ndim == 1:
        pos = pos[None, None, :, None]  # (1, 1, N, 1)
    elif pos.ndim == 3:
        pos = pos[:, :, :, None]  # (B, num_heads, N, 1)
    
    freq = pos * omega  # Broadcasting to (..., N, D/2)

    # Build rotation matrix and apply
    emb_sin = mx.sin(freq)  # (..., N, D/2)
    emb_cos = mx.cos(freq)  # (..., N, D/2)
    
    # MLX version - use tile to match PyTorch's buggy behavior
    emb_sin = mx.tile(emb_sin, (1, 1, 1, 2))  # (..., N, D)
    emb_cos = mx.tile(emb_cos, (1, 1, 1, 2))  # (..., N, D)

    # Reshape x for rotation
    y = x.reshape(*x.shape[:-1], -1, 2)
    y1, y2 = y[..., 0], y[..., 1]
    y_rot = mx.stack([-y2, y1], axis=-1).reshape(x.shape)
    
    return (x * emb_cos) + (y_rot * emb_sin)


def test_rope_difference():
    """Test if RoPE implementations produce the same results."""
    B, num_heads, N, D = 2, 8, 16, 64
    
    # Create same input
    np.random.seed(42)
    x_np = np.random.randn(B, num_heads, N, D).astype(np.float32)
    pos_np = np.arange(N).astype(np.float32)
    
    # PyTorch - use actual vjepa2 implementation
    # The function expects pos as a 1D tensor (just the position indices)
    x_torch = torch.from_numpy(x_np)
    pos_torch = torch.from_numpy(pos_np)  # (N,)
    out_torch = rotate_queries_or_keys_torch(x_torch, pos_torch)
    
    # MLX
    x_mlx = mx.array(x_np)
    pos_mlx = mx.array(pos_np)
    out_mlx = rotate_queries_or_keys_mlx(x_mlx, pos_mlx)
    
    # Compare
    out_torch_np = out_torch.numpy()
    out_mlx_np = np.array(out_mlx)
    
    mae = np.abs(out_torch_np - out_mlx_np).mean()
    cosine = (out_torch_np * out_mlx_np).sum() / (
        np.linalg.norm(out_torch_np) * np.linalg.norm(out_mlx_np)
    )
    
    print(f"\nRoPE comparison:")
    print(f"  MAE: {mae:.6f}")
    print(f"  Cosine similarity: {cosine:.6f}")
    print(f"  PyTorch output: mean={out_torch_np.mean():.6f}, std={out_torch_np.std():.6f}")
    print(f"  MLX output: mean={out_mlx_np.mean():.6f}, std={out_mlx_np.std():.6f}")
    
    # Check if they match
    assert mae < 0.01, f"RoPE outputs differ significantly: MAE={mae}"
    assert cosine > 0.99, f"RoPE outputs differ significantly: cosine={cosine}"


if __name__ == "__main__":
    test_rope_difference()
