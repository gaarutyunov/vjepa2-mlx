"""Test utilities for downloading and managing model weights."""

import hashlib
import urllib.request
from pathlib import Path
from typing import Optional
import logging

logger = logging.getLogger(__name__)


# Model configurations for testing
# Using ViT-Large as it's the smallest pretrained model available
TEST_MODELS = {
    "vitl": {
        "torch_url": "https://dl.fbaipublicfiles.com/vjepa2/vitl.pt",
        "torch_md5": None,  # Will be computed on first download
        "mlx_url": None,  # Will convert from torch
        "mlx_md5": None,
    }
}


def get_test_weights_dir() -> Path:
    """Get the directory for test weights (uses project root weights/ directory)."""
    # Use the main weights directory at project root, not a separate test directory
    weights_dir = Path(__file__).parent.parent / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    return weights_dir


def compute_md5(filepath: Path) -> str:
    """Compute MD5 hash of a file."""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def download_file(url: str, output_path: Path, expected_md5: Optional[str] = None) -> bool:
    """Download a file with progress reporting."""
    if output_path.exists():
        if expected_md5:
            actual_md5 = compute_md5(output_path)
            if actual_md5 == expected_md5:
                logger.info(f"File already exists and checksum matches: {output_path}")
                return True
            else:
                logger.warning(f"File exists but checksum mismatch. Re-downloading...")
                output_path.unlink()
        else:
            logger.info(f"File already exists: {output_path}")
            return True
    
    logger.info(f"Downloading {url} to {output_path}")
    
    try:
        def reporthook(count, block_size, total_size):
            if total_size > 0:
                percent = int(count * block_size * 100 / total_size)
                if count % 50 == 0:  # Log every 50 blocks
                    logger.info(f"Download progress: {percent}%")
        
        urllib.request.urlretrieve(url, output_path, reporthook=reporthook)
        logger.info(f"Download complete: {output_path}")
        
        if expected_md5:
            actual_md5 = compute_md5(output_path)
            if actual_md5 != expected_md5:
                logger.error(f"MD5 mismatch! Expected: {expected_md5}, Got: {actual_md5}")
                output_path.unlink()
                return False
        
        return True
    except Exception as e:
        logger.error(f"Download failed: {e}")
        if output_path.exists():
            output_path.unlink()
        return False


def download_torch_weights(model_name: str = "vitl") -> Optional[Path]:
    """Download PyTorch model weights for testing."""
    if model_name not in TEST_MODELS:
        logger.error(f"Unknown model: {model_name}")
        return None
    
    model_config = TEST_MODELS[model_name]
    weights_dir = get_test_weights_dir()
    # Use simplified naming to match existing weights (vitl.pt)
    output_path = weights_dir / f"{model_name}.pt"
    
    if download_file(model_config["torch_url"], output_path, model_config["torch_md5"]):
        return output_path
    return None


def convert_torch_to_mlx(torch_path: Path, mlx_path: Path) -> bool:
    """Convert PyTorch weights to MLX format."""
    try:
        import torch
        try:
            import mlx.core as mx
            from vjepa2_mlx.convert_weights import convert_state_dict
        except ImportError:
            logger.error("MLX is not available. MLX requires Apple Silicon (M1/M2/M3).")
            return False
        
        logger.info(f"Converting {torch_path} to MLX format")
        
        # Load PyTorch checkpoint
        checkpoint = torch.load(torch_path, map_location='cpu')
        
        # Handle different checkpoint formats (check encoder first!)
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
        
        # Convert to MLX
        mlx_state_dict = convert_state_dict(state_dict)
        
        # Save
        mx.save_safetensors(str(mlx_path), mlx_state_dict)
        logger.info(f"Conversion complete: {mlx_path}")
        
        return True
    except Exception as e:
        logger.error(f"Conversion failed: {e}")
        if mlx_path.exists():
            mlx_path.unlink()
        return False


def get_test_model_weights(model_name: str = "vitl", force_download: bool = False) -> tuple[Optional[Path], Optional[Path]]:
    """
    Get both PyTorch and MLX model weights for testing.
    
    Returns:
        tuple: (torch_path, mlx_path) or (None, None) if download/conversion fails
    """
    weights_dir = get_test_weights_dir()
    # Use simplified naming to match existing weights (vitl.pt, vitl_mlx.safetensors)
    torch_path = weights_dir / f"{model_name}.pt"
    mlx_path = weights_dir / f"{model_name}_mlx.safetensors"
    
    # Check if both already exist
    if not force_download and torch_path.exists() and mlx_path.exists():
        logger.info(f"Using cached weights: {torch_path}, {mlx_path}")
        return torch_path, mlx_path
    
    # Download PyTorch weights
    if force_download or not torch_path.exists():
        torch_path = download_torch_weights(model_name)
        if torch_path is None:
            return None, None
    
    # Convert to MLX
    if force_download or not mlx_path.exists():
        if not convert_torch_to_mlx(torch_path, mlx_path):
            return None, None
    
    return torch_path, mlx_path


if __name__ == "__main__":
    # Test the download and conversion
    logging.basicConfig(level=logging.INFO)
    torch_path, mlx_path = get_test_model_weights("vitl")
    if torch_path and mlx_path:
        print(f"PyTorch weights: {torch_path}")
        print(f"MLX weights: {mlx_path}")
    else:
        print("Failed to download/convert weights")
