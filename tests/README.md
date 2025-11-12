# Tests

This directory contains tests for the V-JEPA 2 MLX implementation.

## Setup

### Recommended: Use Docker for Testing

The easiest way to run tests is using Docker, which automatically sets up all dependencies including vjepa2:

```bash
# Build the Docker test environment
./scripts/docker_test.sh build

# Run tests in Docker
./scripts/docker_test.sh test
```

### Manual Setup (Advanced)

If you need to run tests locally outside Docker:

```bash
# Install test dependencies
pip install -r requirements-test.txt

# Install main package
pip install -e .

# IMPORTANT: Model comparison tests require vjepa2 to be installed
# Install vjepa2 from GitHub for comparison tests
cd ..
git clone https://github.com/facebookresearch/vjepa2.git
cd vjepa2
pip install -e .
cd ../vjepa2-mlx
```

**Note:** Model comparison tests will be skipped if vjepa2 is not installed.

## Running Tests

### Run All Tests

```bash
pytest tests/
```

### Run Specific Test File

```bash
pytest tests/test_model_comparison.py -v
```

### Run with Verbose Output

```bash
pytest tests/test_model_comparison.py -v -s
```

### Skip Slow Tests

```bash
pytest tests/ -m "not slow"
```

### Run Only Tests That Don't Require Model Weights

```bash
pytest tests/ -m "not requires_weights"
```

## Test Structure

- `conftest.py` - Shared pytest configuration and fixtures
- `test_utils.py` - Utilities for downloading and managing test model weights
- `test_model_comparison.py` - Main comparison tests between PyTorch and MLX models

Model weights are stored in the project root `weights/` directory (shared with training scripts).

## Model Weights

The tests automatically download the ViT-Large model weights on first run. These weights are cached in the project root `weights/` directory (shared with training scripts) to avoid re-downloading on subsequent runs.

The weights are also cached in CI/CD pipelines using GitHub Actions cache.

## Test Markers

- `@pytest.mark.slow` - Tests that take a long time to run
- `@pytest.mark.requires_weights` - Tests that require model weights
- `@pytest.mark.requires_torch` - Tests that require PyTorch

## CI/CD

Tests are automatically run on GitHub Actions for:
- Pull requests
- Pushes to main/develop branches
- Manual workflow dispatch

The CI pipeline:
1. Sets up Python environment
2. Caches pip packages
3. Caches model weights
4. Installs dependencies
5. Clones and installs vjepa2 repository
6. Runs tests

## Troubleshooting

### Import Errors

If you get import errors for `vjepa2` models, ensure the vjepa2 repository is installed:

```bash
cd ..
git clone https://github.com/facebookresearch/vjepa2.git
cd vjepa2
pip install -e .
```

### Model Weight Download Failures

If model weights fail to download, check your internet connection and try again. The weights are large files (~1GB) and may take time to download.

You can also manually download the weights from:
https://dl.fbaipublicfiles.com/vjepa2/vitl-16x2x3.pth.tar

And place them in `weights/vitl_torch.pth.tar`

### PyTorch CPU vs GPU

The tests use PyTorch CPU version by default for compatibility. If you have a GPU and want to use it, you can install the CUDA version of PyTorch.

### MLX on Non-Apple Silicon

MLX requires Apple Silicon (M1/M2/M3) hardware. The tests will skip if run on non-Apple hardware.
