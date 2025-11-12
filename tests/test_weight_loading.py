"""Test to verify weights are loaded correctly from safetensors."""
import sys
from pathlib import Path
import mlx.core as mx
import torch
import numpy as np

# Get paths
test_dir = Path(__file__).parent
weights_dir = test_dir.parent / "weights"
vjepa2_path = Path("/tmp/vjepa2")
if vjepa2_path.exists():
    sys.path.insert(0, str(vjepa2_path))

from vjepa2_mlx.models.vision_transformer import VisionTransformer

def test_weight_loading():
    """Verify that weights are correctly loaded from safetensors."""
    
    # Load PyTorch weights
    torch_weights_path = weights_dir / "vitl.pt"
    print(f"Loading PyTorch weights from {torch_weights_path}")
    checkpoint = torch.load(torch_weights_path, map_location='cpu')
    
    if 'encoder' in checkpoint:
        torch_state = checkpoint['encoder']
    else:
        torch_state = checkpoint
    
    # Remove prefixes
    torch_state = {k.replace('module.', '').replace('backbone.', ''): v 
                   for k, v in torch_state.items()}
    
    # Load MLX weights
    mlx_weights_path = weights_dir / "vitl_mlx.safetensors"
    print(f"Loading MLX weights from {mlx_weights_path}")
    mlx_weights = mx.load(str(mlx_weights_path))
    
    print(f"\nPyTorch state_dict has {len(torch_state)} keys")
    print(f"MLX weights has {len(mlx_weights)} keys")
    
    # Compare a few key weights
    test_keys = [
        'patch_embed.proj.weight',
        'blocks.0.norm1.weight',
        'blocks.0.attn.qkv.weight',
        'blocks.0.mlp.fc1.weight',
    ]
    
    print(f"\nComparing weights:")
    all_match = True
    
    for key in test_keys:
        if key not in torch_state:
            print(f"  ❌ {key}: NOT IN PYTORCH STATE")
            all_match = False
            continue
        if key not in mlx_weights:
            print(f"  ❌ {key}: NOT IN MLX WEIGHTS")
            all_match = False
            continue
        
        torch_w = torch_state[key].numpy()
        mlx_w = np.array(mlx_weights[key])
        
        # For Conv3d, account for transpose
        if 'proj.weight' in key and torch_w.ndim == 5:
            # PyTorch: (O, I, D, H, W), MLX: (O, D, H, W, I)
            torch_w_transposed = torch_w.transpose(0, 2, 3, 4, 1)
            mae = np.abs(torch_w_transposed - mlx_w).mean()
            print(f"  {key}: PyTorch {torch_w.shape} -> {torch_w_transposed.shape}, MLX {mlx_w.shape}, MAE: {mae:.10f}")
        else:
            mae = np.abs(torch_w - mlx_w).mean()
            print(f"  {key}: PyTorch {torch_w.shape}, MLX {mlx_w.shape}, MAE: {mae:.10f}")
        
        if mae > 1e-6:
            print(f"    ❌ MAE too high!")
            all_match = False
        else:
            print(f"    ✅ Match")
    
    # Now load into model and check
    print(f"\nLoading weights into MLX model...")
    model = VisionTransformer(
        img_size=(224, 224),
        patch_size=16,
        num_frames=16,
        tubelet_size=2,
        in_chans=3,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        qkv_bias=True,
        use_silu=False,
        wide_silu=False,
        use_rope=True,
    )
    
    # Load weights
    model.load_weights(list(mlx_weights.items()), strict=False)
    
    # Check if weights were loaded
    print(f"\nVerifying weights in model:")
    model_patch_weight = model.patch_embed.proj.weight
    file_patch_weight = mlx_weights['patch_embed.proj.weight']
    
    mae = np.abs(np.array(model_patch_weight) - np.array(file_patch_weight)).mean()
    print(f"  patch_embed.proj.weight MAE: {mae:.10f}")
    
    if mae < 1e-8:
        print(f"  ✅ Weights loaded correctly into model")
    else:
        print(f"  ❌ Weights NOT loaded correctly!")
        all_match = False
    
    # Check a block weight
    model_block0_norm1_weight = model.blocks[0].norm1.weight
    file_block0_norm1_weight = mlx_weights['blocks.0.norm1.weight']
    
    mae = np.abs(np.array(model_block0_norm1_weight) - np.array(file_block0_norm1_weight)).mean()
    print(f"  blocks.0.norm1.weight MAE: {mae:.10f}")
    
    if mae < 1e-8:
        print(f"  ✅ Block weights loaded correctly")
    else:
        print(f"  ❌ Block weights NOT loaded correctly!")
        all_match = False
    
    if all_match:
        print(f"\n✅ ALL WEIGHTS MATCH!")
        return True
    else:
        print(f"\n❌ SOME WEIGHTS DON'T MATCH!")
        return False


if __name__ == "__main__":
    success = test_weight_loading()
    sys.exit(0 if success else 1)
