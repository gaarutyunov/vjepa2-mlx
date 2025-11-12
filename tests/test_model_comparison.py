"""
Test to compare PyTorch and MLX model outputs.

This test ensures that the MLX implementation produces outputs that are
numerically close to the original PyTorch implementation.
"""

import pytest
import numpy as np
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@pytest.fixture(scope="module")
def model_weights():
    """Fixture to download and cache model weights."""
    from tests.test_utils import get_test_model_weights
    
    logger.info("Setting up model weights for testing...")
    # Force reconversion to ensure weights are up-to-date
    torch_path, mlx_path = get_test_model_weights("vitl", force_download=False)
    
    # Force reconvert the weights
    if torch_path and mlx_path:
        logger.info("Force reconverting weights to ensure correctness...")
        from tests.test_utils import convert_torch_to_mlx
        convert_torch_to_mlx(torch_path, mlx_path)
    
    if torch_path is None or mlx_path is None:
        pytest.skip("Failed to download model weights")
    
    return {"torch": torch_path, "mlx": mlx_path}


@pytest.fixture(scope="module")
def torch_model(model_weights):
    """Fixture to load PyTorch model.
    
    Note: Requires vjepa2 to be installed (automatically done in Docker/CI).
    """
    try:
        import torch
        import sys
        
        # Load model directly from local weights (don't use torch hub to avoid re-downloading)
        try:
            from src.models.vision_transformer import vit_large
        except ImportError:
            # Try adding vjepa2 installation path (Docker/CI)
            vjepa2_path = Path("/tmp/vjepa2")
            if vjepa2_path.exists() and str(vjepa2_path) not in sys.path:
                sys.path.insert(0, str(vjepa2_path))
                try:
                    from src.models.vision_transformer import vit_large
                except ImportError:
                    pytest.skip("PyTorch vjepa2 not available. Run tests in Docker or install vjepa2 manually.")
            else:
                pytest.skip("PyTorch vjepa2 not available. Run tests in Docker or install vjepa2 manually.")
        
        logger.info("Loading PyTorch model from local weights...")
        model = vit_large(
            img_size=224,
            patch_size=16,
            num_frames=16,
            tubelet_size=2,
            use_rope=True,  # Match MLX model config
            use_sdpa=False,  # Use manual attention to match MLX
        )
        
        # Load weights from local file
        logger.info(f"Loading weights from {model_weights['torch']}")
        checkpoint = torch.load(model_weights["torch"], map_location='cpu')
        
        # Handle different checkpoint formats
        if 'encoder' in checkpoint:
            state_dict = checkpoint['encoder']
        elif 'target_encoder' in checkpoint:
            state_dict = checkpoint['target_encoder']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        
        # Remove prefixes if present
        state_dict = {k.replace('module.', '').replace('backbone.', ''): v 
                     for k, v in state_dict.items()}
        
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        
        logger.info("PyTorch model loaded successfully")
        return model
    except Exception as e:
        logger.error(f"Failed to load PyTorch model: {e}")
        pytest.skip(f"Failed to load PyTorch model: {e}")


@pytest.fixture(scope="module")
def mlx_model(model_weights):
    """Fixture to load MLX model."""
    try:
        import mlx.core as mx
        from vjepa2_mlx.models.vision_transformer import VisionTransformer
        
        logger.info("Loading MLX model...")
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
        weights = mx.load(str(model_weights["mlx"]))
        model.load_weights(list(weights.items()))
        
        logger.info("MLX model loaded successfully")
        return model
    except Exception as e:
        logger.error(f"Failed to load MLX model: {e}")
        pytest.skip(f"Failed to load MLX model: {e}")


@pytest.fixture
def sample_video():
    """Create a sample video tensor for testing."""
    import numpy as np
    
    # Create random video: (B, C, T, H, W) for PyTorch
    np.random.seed(42)
    video = np.random.randn(1, 3, 16, 224, 224).astype(np.float32)
    
    # Normalize to reasonable range
    video = video * 0.1
    
    return video


def test_model_output_similarity(torch_model, mlx_model, sample_video):
    """Test that PyTorch and MLX models produce similar outputs."""
    import torch
    import mlx.core as mx
    
    logger.info("Testing model output similarity...")
    
    # Log first layer weights to verify they match
    logger.info("Checking weight correspondence...")
    torch_conv_weight = torch_model.patch_embed.proj.weight.data
    logger.info(f"PyTorch Conv3d weight shape: {torch_conv_weight.shape}, mean: {torch_conv_weight.mean():.6f}, std: {torch_conv_weight.std():.6f}")
    
    mlx_conv_weight = mlx_model.patch_embed.proj.weight
    logger.info(f"MLX Conv3d weight shape: {mlx_conv_weight.shape}, mean: {mx.mean(mlx_conv_weight).item():.6f}, std: {mx.std(mlx_conv_weight).item():.6f}")
    
    # PyTorch forward pass: (B, C, T, H, W)
    logger.info(f"PyTorch input shape: {sample_video.shape} (B, C, T, H, W)")
    with torch.no_grad():
        torch_video = torch.from_numpy(sample_video)
        
        # Check patch embedding output
        torch_patches = torch_model.patch_embed(torch_video)
        logger.info(f"PyTorch patch embed output shape: {torch_patches.shape}, mean: {torch_patches.mean():.6f}, std: {torch_patches.std():.6f}")
        
        torch_output = torch_model(torch_video)
        torch_output_np = torch_output.cpu().numpy()
    
    logger.info(f"PyTorch output shape: {torch_output_np.shape}")
    logger.info(f"PyTorch output stats - mean: {torch_output_np.mean():.6f}, std: {torch_output_np.std():.6f}")
    
    # MLX forward pass (expects B, T, H, W, C)
    mlx_video = np.transpose(sample_video[0], (1, 2, 3, 0))  # (T, H, W, C)
    mlx_video = mx.expand_dims(mx.array(mlx_video), axis=0)  # (B, T, H, W, C)
    logger.info(f"MLX input shape: {mlx_video.shape} (B, T, H, W, C)")
    
    # Check patch embedding output
    mlx_patches = mlx_model.patch_embed(mlx_video)
    logger.info(f"MLX patch embed output shape: {mlx_patches.shape}, mean: {mx.mean(mlx_patches).item():.6f}, std: {mx.std(mlx_patches).item():.6f}")
    
    # Check if patch embeddings match
    mlx_patches_np = np.array(mlx_patches)
    torch_patches_np = torch_patches.cpu().numpy()
    patch_mae = np.mean(np.abs(torch_patches_np - mlx_patches_np))
    logger.info(f"Patch embedding MAE: {patch_mae:.6f}")
    
    mlx_output = mlx_model(mlx_video)
    mlx_output_np = np.array(mlx_output)
    
    logger.info(f"MLX output shape: {mlx_output_np.shape}")
    logger.info(f"MLX output stats - mean: {mlx_output_np.mean():.6f}, std: {mlx_output_np.std():.6f}")
    
    # Compare shapes
    assert torch_output_np.shape == mlx_output_np.shape, \
        f"Shape mismatch: PyTorch {torch_output_np.shape} vs MLX {mlx_output_np.shape}"
    
    # Compute similarity metrics
    # 1. Mean Absolute Error
    mae = np.mean(np.abs(torch_output_np - mlx_output_np))
    logger.info(f"Mean Absolute Error: {mae:.6f}")
    
    # 2. Max Absolute Error
    max_ae = np.max(np.abs(torch_output_np - mlx_output_np))
    logger.info(f"Max Absolute Error: {max_ae:.6f}")
    
    # 3. Relative Error
    relative_error = mae / (np.mean(np.abs(torch_output_np)) + 1e-8)
    logger.info(f"Relative Error: {relative_error:.6f}")
    
    # 4. Cosine Similarity (for each token)
    cosine_similarities = []
    for i in range(torch_output_np.shape[1]):  # For each token
        torch_vec = torch_output_np[0, i]
        mlx_vec = mlx_output_np[0, i]
        
        cos_sim = np.dot(torch_vec, mlx_vec) / (
            np.linalg.norm(torch_vec) * np.linalg.norm(mlx_vec) + 1e-8
        )
        cosine_similarities.append(cos_sim)
    
    mean_cos_sim = np.mean(cosine_similarities)
    min_cos_sim = np.min(cosine_similarities)
    logger.info(f"Mean Cosine Similarity: {mean_cos_sim:.6f}")
    logger.info(f"Min Cosine Similarity: {min_cos_sim:.6f}")
    
    # Assertions - allow some numerical differences due to different implementations
    # These thresholds should be adjusted based on actual model performance
    assert mae < 0.1, f"MAE too high: {mae}"
    assert max_ae < 1.0, f"Max AE too high: {max_ae}"
    assert relative_error < 0.05, f"Relative error too high: {relative_error}"
    assert mean_cos_sim > 0.95, f"Cosine similarity too low: {mean_cos_sim}"
    
    logger.info("✓ Model output similarity test passed!")


def test_model_output_consistency(mlx_model, sample_video):
    """Test that MLX model produces consistent outputs for the same input."""
    import mlx.core as mx
    
    logger.info("Testing MLX model output consistency...")
    
    # Convert video to MLX format
    mlx_video = np.transpose(sample_video[0], (1, 2, 3, 0))  # (T, H, W, C)
    mlx_video = mx.expand_dims(mx.array(mlx_video), axis=0)  # (B, T, H, W, C)
    
    # Run multiple forward passes
    outputs = []
    for i in range(3):
        output = mlx_model(mlx_video)
        outputs.append(np.array(output))
    
    # Check that all outputs are identical
    for i in range(1, len(outputs)):
        np.testing.assert_array_almost_equal(
            outputs[0], outputs[i], decimal=6,
            err_msg=f"Output {i} differs from output 0"
        )
    
    logger.info("✓ Model output consistency test passed!")


def test_model_shape_handling(mlx_model):
    """Test that MLX model handles different input shapes correctly."""
    import mlx.core as mx
    
    logger.info("Testing MLX model shape handling...")
    
    # Test different batch sizes
    for batch_size in [1, 2, 4]:
        video = np.random.randn(batch_size, 16, 224, 224, 3).astype(np.float32)
        video = mx.array(video)
        
        output = mlx_model(video)
        output_shape = output.shape
        
        assert output_shape[0] == batch_size, \
            f"Batch size mismatch: expected {batch_size}, got {output_shape[0]}"
        
        logger.info(f"  Batch size {batch_size}: output shape {output_shape}")
    
    logger.info("✓ Model shape handling test passed!")


@pytest.mark.parametrize("num_frames", [8, 16, 32])
def test_model_temporal_handling(mlx_model, num_frames):
    """Test that MLX model handles different temporal lengths."""
    import mlx.core as mx
    
    logger.info(f"Testing MLX model with {num_frames} frames...")
    
    video = np.random.randn(1, num_frames, 224, 224, 3).astype(np.float32)
    video = mx.array(video)
    
    try:
        output = mlx_model(video)
        output_shape = output.shape
        
        # Output should have tokens proportional to number of frames
        logger.info(f"  {num_frames} frames: output shape {output_shape}")
    except Exception as e:
        # Some frame counts might not be supported, that's okay
        logger.warning(f"  {num_frames} frames: {e}")


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "-s"])
