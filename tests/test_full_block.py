"""Test a full transformer block to identify the issue."""
import sys
import os
from pathlib import Path
import torch
import mlx.core as mx
import numpy as np

# Add vjepa2 to path
vjepa2_paths = [
    Path("/tmp/vjepa2"),  # Docker/CI
    Path(__file__).parent.parent.parent / "vjepa2" / "src",  # Local
]

for vjepa2_path in vjepa2_paths:
    if vjepa2_path.exists():
        sys.path.insert(0, str(vjepa2_path))
        break

from models.utils.modules import Block as TorchBlock
from vjepa2_mlx.utils.modules import Block as MLXBlock


def copy_block_weights(mlx_block, torch_block):
    """Copy weights from PyTorch block to MLX block."""
    # Normalization layers
    mlx_block.norm1.weight = mx.array(torch_block.norm1.weight.detach().numpy())
    mlx_block.norm1.bias = mx.array(torch_block.norm1.bias.detach().numpy())
    mlx_block.norm2.weight = mx.array(torch_block.norm2.weight.detach().numpy())
    mlx_block.norm2.bias = mx.array(torch_block.norm2.bias.detach().numpy())
    
    # Attention QKV
    mlx_block.attn.qkv.weight = mx.array(torch_block.attn.qkv.weight.detach().numpy())
    mlx_block.attn.qkv.bias = mx.array(torch_block.attn.qkv.bias.detach().numpy())
    
    # Attention projection
    mlx_block.attn.proj.weight = mx.array(torch_block.attn.proj.weight.detach().numpy())
    mlx_block.attn.proj.bias = mx.array(torch_block.attn.proj.bias.detach().numpy())
    
    # MLP
    mlx_block.mlp.fc1.weight = mx.array(torch_block.mlp.fc1.weight.detach().numpy())
    mlx_block.mlp.fc1.bias = mx.array(torch_block.mlp.fc1.bias.detach().numpy())
    mlx_block.mlp.fc2.weight = mx.array(torch_block.mlp.fc2.weight.detach().numpy())
    mlx_block.mlp.fc2.bias = mx.array(torch_block.mlp.fc2.bias.detach().numpy())


def test_full_block():
    """Test a complete transformer block with RoPE."""
    dim = 1024
    num_heads = 16
    grid_size = 14
    
    # Create blocks
    torch_block = TorchBlock(
        dim=dim,
        num_heads=num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=torch.nn.GELU,
        wide_silu=True,
        norm_layer=lambda d: torch.nn.LayerNorm(d, eps=1e-6),
        use_sdpa=False,  # Use manual attention to match MLX
        is_causal=False,
        grid_size=grid_size,
        use_rope=True,
    )
    torch_block.eval()
    
    mlx_block = MLXBlock(
        dim=dim,
        num_heads=num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        use_silu=False,
        wide_silu=True,
        grid_size=grid_size,
        use_rope=True,
    )
    
    # Copy weights
    copy_block_weights(mlx_block, torch_block)
    
    # Create input (representing video patches)
    np.random.seed(42)
    B, N, C = 2, grid_size * grid_size, dim  # 2 batches, 196 tokens, 1024 dim
    x_np = np.random.randn(B, N, C).astype(np.float32)
    
    # PyTorch forward
    x_torch = torch.from_numpy(x_np)
    with torch.no_grad():
        out_torch = torch_block(x_torch, T=1, H_patches=grid_size, W_patches=grid_size)
    
    # MLX forward
    x_mlx = mx.array(x_np)
    out_mlx = mlx_block(x_mlx, T=1, H_patches=grid_size, W_patches=grid_size)
    
    # Compare
    out_torch_np = out_torch.detach().numpy()
    out_mlx_np = np.array(out_mlx)
    
    mae = np.abs(out_torch_np - out_mlx_np).mean()
    max_diff = np.abs(out_torch_np - out_mlx_np).max()
    cosine = (out_torch_np * out_mlx_np).sum() / (
        np.linalg.norm(out_torch_np) * np.linalg.norm(out_mlx_np)
    )
    
    print(f"\n{'='*60}")
    print(f"Full Block Comparison:")
    print(f"{'='*60}")
    print(f"  Input shape: {x_np.shape}")
    print(f"  MAE: {mae:.10f}")
    print(f"  Max diff: {max_diff:.10f}")
    print(f"  Cosine similarity: {cosine:.10f}")
    print(f"  PyTorch: mean={out_torch_np.mean():.6f}, std={out_torch_np.std():.6f}")
    print(f"  MLX: mean={out_mlx_np.mean():.6f}, std={out_mlx_np.std():.6f}")
    print(f"{'='*60}\n")
    
    if mae > 0.01:
        print(f"❌ FAILED: MAE too high: {mae}")
        return False
    elif cosine < 0.99:
        print(f"❌ FAILED: Cosine similarity too low: {cosine}")
        return False
    else:
        print(f"✅ PASSED: Block outputs match!")
        return True


if __name__ == "__main__":
    success = test_full_block()
    sys.exit(0 if success else 1)
