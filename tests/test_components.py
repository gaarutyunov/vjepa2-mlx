"""
Test individual model components to identify source of numerical differences.
"""
import sys
import os
from pathlib import Path
import torch
import mlx.core as mx
import mlx.nn as mlx_nn
import numpy as np
import pytest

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


def test_layernorm():
    """Test LayerNorm with eps=1e-6."""
    dim = 1024
    np.random.seed(42)
    x_np = np.random.randn(2, 100, dim).astype(np.float32)
    
    # PyTorch
    torch_ln = torch.nn.LayerNorm(dim, eps=1e-6)
    x_torch = torch.from_numpy(x_np)
    out_torch = torch_ln(x_torch)
    
    # MLX
    mlx_ln = mlx_nn.LayerNorm(dim, eps=1e-6)
    # Copy weights from torch
    mlx_ln.weight = mx.array(torch_ln.weight.detach().numpy())
    mlx_ln.bias = mx.array(torch_ln.bias.detach().numpy())
    
    x_mlx = mx.array(x_np)
    out_mlx = mlx_ln(x_mlx)
    
    # Compare
    out_torch_np = out_torch.detach().numpy()
    out_mlx_np = np.array(out_mlx)
    
    mae = np.abs(out_torch_np - out_mlx_np).mean()
    cosine = (out_torch_np * out_mlx_np).sum() / (
        np.linalg.norm(out_torch_np) * np.linalg.norm(out_mlx_np)
    )
    
    print(f"\nLayerNorm comparison:")
    print(f"  MAE: {mae:.10f}")
    print(f"  Cosine similarity: {cosine:.10f}")
    
    assert mae < 1e-6, f"LayerNorm MAE too high: {mae}"
    assert cosine > 0.9999, f"LayerNorm cosine similarity too low: {cosine}"


def test_mlp():
    """Test MLP module."""
    dim = 1024
    hidden_dim = 4096
    np.random.seed(42)
    x_np = np.random.randn(2, 100, dim).astype(np.float32)
    
    # PyTorch
    from models.utils.modules import MLP as TorchMLP
    torch_mlp = TorchMLP(in_features=dim, hidden_features=hidden_dim, act_layer=torch.nn.GELU, drop=0.0)
    torch_mlp.eval()
    x_torch = torch.from_numpy(x_np)
    with torch.no_grad():
        out_torch = torch_mlp(x_torch)
    
    # MLX
    from vjepa2_mlx.utils.modules import MLP as MLXMLP
    mlx_mlp = MLXMLP(in_features=dim, hidden_features=hidden_dim, use_silu=False, drop=0.0)
    
    # Copy weights (PyTorch: out_features x in_features, MLX: same)
    mlx_mlp.fc1.weight = mx.array(torch_mlp.fc1.weight.detach().numpy())
    mlx_mlp.fc1.bias = mx.array(torch_mlp.fc1.bias.detach().numpy())
    mlx_mlp.fc2.weight = mx.array(torch_mlp.fc2.weight.detach().numpy())
    mlx_mlp.fc2.bias = mx.array(torch_mlp.fc2.bias.detach().numpy())
    
    x_mlx = mx.array(x_np)
    out_mlx = mlx_mlp(x_mlx)
    
    # Compare
    out_torch_np = out_torch.detach().numpy()
    out_mlx_np = np.array(out_mlx)
    
    mae = np.abs(out_torch_np - out_mlx_np).mean()
    cosine = (out_torch_np * out_mlx_np).sum() / (
        np.linalg.norm(out_torch_np) * np.linalg.norm(out_mlx_np)
    )
    
    print(f"\nMLP comparison:")
    print(f"  MAE: {mae:.6f}")
    print(f"  Cosine similarity: {cosine:.6f}")
    print(f"  PyTorch: mean={out_torch_np.mean():.6f}, std={out_torch_np.std():.6f}")
    print(f"  MLX: mean={out_mlx_np.mean():.6f}, std={out_mlx_np.std():.6f}")
    
    assert mae < 0.01, f"MLP MAE too high: {mae}"
    assert cosine > 0.99, f"MLP cosine similarity too low: {cosine}"


def test_attention_qkv_projection():
    """Test just the QKV projection without attention computation."""
    dim = 1024
    num_heads = 16
    np.random.seed(42)
    x_np = np.random.randn(2, 100, dim).astype(np.float32)
    
    # PyTorch
    from models.utils.modules import RoPEAttention as TorchRoPEAttention
    torch_attn = TorchRoPEAttention(
        dim=dim,
        num_heads=num_heads,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        use_sdpa=False,  # Use manual attention for comparison
        grid_size=14,
    )
    torch_attn.eval()
    
    x_torch = torch.from_numpy(x_np)
    with torch.no_grad():
        qkv_torch = torch_attn.qkv(x_torch)
    
    # MLX
    from vjepa2_mlx.utils.modules import RoPEAttention as MLXRoPEAttention
    mlx_attn = MLXRoPEAttention(
        dim=dim,
        num_heads=num_heads,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        grid_size=14,
    )
    
    # Copy QKV weights
    mlx_attn.qkv.weight = mx.array(torch_attn.qkv.weight.detach().numpy())
    mlx_attn.qkv.bias = mx.array(torch_attn.qkv.bias.detach().numpy())
    
    x_mlx = mx.array(x_np)
    qkv_mlx = mlx_attn.qkv(x_mlx)
    
    # Compare
    qkv_torch_np = qkv_torch.detach().numpy()
    qkv_mlx_np = np.array(qkv_mlx)
    
    mae = np.abs(qkv_torch_np - qkv_mlx_np).mean()
    cosine = (qkv_torch_np * qkv_mlx_np).sum() / (
        np.linalg.norm(qkv_torch_np) * np.linalg.norm(qkv_mlx_np)
    )
    
    print(f"\nQKV projection comparison:")
    print(f"  MAE: {mae:.10f}")
    print(f"  Cosine similarity: {cosine:.10f}")
    
    assert mae < 1e-5, f"QKV projection MAE too high: {mae}"
    assert cosine > 0.9999, f"QKV projection cosine similarity too low: {cosine}"


def test_attention_without_rope():
    """Test attention computation without RoPE to isolate the attention mechanism."""
    dim = 1024
    num_heads = 16
    head_dim = dim // num_heads
    np.random.seed(42)
    
    # Create Q, K, V directly
    B, N = 2, 100
    q_np = np.random.randn(B, num_heads, N, head_dim).astype(np.float32)
    k_np = np.random.randn(B, num_heads, N, head_dim).astype(np.float32)
    v_np = np.random.randn(B, num_heads, N, head_dim).astype(np.float32)
    
    scale = head_dim ** -0.5
    
    # PyTorch manual attention
    q_torch = torch.from_numpy(q_np)
    k_torch = torch.from_numpy(k_np)
    v_torch = torch.from_numpy(v_np)
    
    with torch.no_grad():
        attn_torch = (q_torch @ k_torch.transpose(-2, -1)) * scale
        attn_torch = attn_torch.softmax(dim=-1)
        out_torch = attn_torch @ v_torch
    
    # MLX manual attention
    q_mlx = mx.array(q_np)
    k_mlx = mx.array(k_np)
    v_mlx = mx.array(v_np)
    
    attn_mlx = (q_mlx @ k_mlx.transpose(0, 1, 3, 2)) * scale
    attn_mlx = mx.softmax(attn_mlx, axis=-1)
    out_mlx = attn_mlx @ v_mlx
    
    # Compare attention weights
    attn_torch_np = attn_torch.detach().numpy()
    attn_mlx_np = np.array(attn_mlx)
    
    attn_mae = np.abs(attn_torch_np - attn_mlx_np).mean()
    attn_max_diff = np.abs(attn_torch_np - attn_mlx_np).max()
    
    print(f"\nAttention weights comparison:")
    print(f"  MAE: {attn_mae:.10f}")
    print(f"  Max diff: {attn_max_diff:.10f}")
    
    # Compare output
    out_torch_np = out_torch.detach().numpy()
    out_mlx_np = np.array(out_mlx)
    
    mae = np.abs(out_torch_np - out_mlx_np).mean()
    cosine = (out_torch_np * out_mlx_np).sum() / (
        np.linalg.norm(out_torch_np) * np.linalg.norm(out_mlx_np)
    )
    
    print(f"\nAttention output comparison:")
    print(f"  MAE: {mae:.10f}")
    print(f"  Cosine similarity: {cosine:.10f}")
    
    assert mae < 1e-6, f"Attention MAE too high: {mae}"
    assert cosine > 0.9999, f"Attention cosine similarity too low: {cosine}"


def test_gelu_activation():
    """Test GELU activation function."""
    np.random.seed(42)
    x_np = np.random.randn(100, 1024).astype(np.float32)
    
    # PyTorch
    x_torch = torch.from_numpy(x_np)
    out_torch = torch.nn.functional.gelu(x_torch)
    
    # MLX
    x_mlx = mx.array(x_np)
    out_mlx = mlx_nn.gelu(x_mlx)
    
    # Compare
    out_torch_np = out_torch.detach().numpy()
    out_mlx_np = np.array(out_mlx)
    
    mae = np.abs(out_torch_np - out_mlx_np).mean()
    max_diff = np.abs(out_torch_np - out_mlx_np).max()
    
    print(f"\nGELU comparison:")
    print(f"  MAE: {mae:.10f}")
    print(f"  Max diff: {max_diff:.10f}")
    
    assert mae < 1e-6, f"GELU MAE too high: {mae}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
