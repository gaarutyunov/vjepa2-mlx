"""Test patch embedding to ensure Conv3d weights are correctly converted."""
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

from models.utils.patch_embed import PatchEmbed3D as TorchPatchEmbed
from vjepa2_mlx.utils.patch_embed import PatchEmbed3D as MLXPatchEmbed


def test_patch_embed():
    """Test patch embedding with Conv3d weight transposition."""
    # Parameters
    img_size = (224, 224)
    patch_size = 16
    tubelet_size = 2
    num_frames = 16
    in_chans = 3
    embed_dim = 1024
    
    # Create patch embeddings
    torch_pe = TorchPatchEmbed(
        patch_size=patch_size,
        tubelet_size=tubelet_size,
        in_chans=in_chans,
        embed_dim=embed_dim,
    )
    torch_pe.eval()
    
    mlx_pe = MLXPatchEmbed(
        patch_size=patch_size,
        tubelet_size=tubelet_size,
        in_chans=in_chans,
        embed_dim=embed_dim,
    )
    
    # Copy weights with proper transposition for Conv3d
    # PyTorch Conv3d: (out_channels, in_channels, depth, height, width)
    # MLX Conv3d: (out_channels, depth, height, width, in_channels)
    torch_weight = torch_pe.proj.weight.detach().numpy()
    print(f"PyTorch Conv3d weight shape: {torch_weight.shape}")
    
    # Transpose: (O, I, D, H, W) -> (O, D, H, W, I)
    mlx_weight = torch_weight.transpose(0, 2, 3, 4, 1)
    print(f"MLX Conv3d weight shape after transpose: {mlx_weight.shape}")
    
    mlx_pe.proj.weight = mx.array(mlx_weight)
    if torch_pe.proj.bias is not None:
        mlx_pe.proj.bias = mx.array(torch_pe.proj.bias.detach().numpy())
    
    # Create input
    np.random.seed(42)
    # PyTorch: (B, C, T, H, W)
    video_torch = np.random.randn(1, in_chans, num_frames, img_size[0], img_size[1]).astype(np.float32)
    
    # MLX: (B, T, H, W, C)
    video_mlx = video_torch[0].transpose(1, 2, 3, 0)  # (T, H, W, C)
    video_mlx = video_mlx[np.newaxis, ...]  # (B, T, H, W, C)
    
    # Forward pass
    x_torch = torch.from_numpy(video_torch)
    with torch.no_grad():
        out_torch = torch_pe(x_torch)
    
    x_mlx = mx.array(video_mlx)
    out_mlx = mlx_pe(x_mlx)
    
    # Compare
    out_torch_np = out_torch.detach().numpy()
    out_mlx_np = np.array(out_mlx)
    
    mae = np.abs(out_torch_np - out_mlx_np).mean()
    max_diff = np.abs(out_torch_np - out_mlx_np).max()
    cosine = (out_torch_np * out_mlx_np).sum() / (
        np.linalg.norm(out_torch_np) * np.linalg.norm(out_mlx_np)
    )
    
    print(f"\n{'='*60}")
    print(f"Patch Embedding Comparison:")
    print(f"{'='*60}")
    print(f"  PyTorch input shape: {video_torch.shape} (B, C, T, H, W)")
    print(f"  MLX input shape: {video_mlx.shape} (B, T, H, W, C)")
    print(f"  PyTorch output shape: {out_torch_np.shape}")
    print(f"  MLX output shape: {out_mlx_np.shape}")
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
        print(f"✅ PASSED: Patch embedding outputs match!")
        return True


if __name__ == "__main__":
    success = test_patch_embed()
    sys.exit(0 if success else 1)
