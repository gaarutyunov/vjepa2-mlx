# Installation Guide

This guide provides step-by-step instructions for installing V-JEPA 2 MLX on Apple Silicon.

## Prerequisites

- **Hardware**: Apple Silicon Mac (M1, M2, M3, or later)
- **OS**: macOS 13.0 (Ventura) or later
- **Python**: 3.11 or 3.12

## Installation Steps

### 1. Check Python Version

```bash
python3 --version
```

Ensure you have Python 3.11 or later. If not, install it via [python.org](https://www.python.org/downloads/) or Homebrew:

```bash
brew install python@3.12
```

### 2. Create Virtual Environment

It's recommended to use a virtual environment to avoid dependency conflicts:

```bash
# Navigate to the project directory
cd vjepa2-mlx

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate
```

### 3. Install Dependencies

#### Option A: Install with pip (recommended)

```bash
# Install core dependencies
pip install -r requirements.txt

# Install the package in editable mode
pip install -e .
```

#### Option B: Install with development dependencies

```bash
# Install all dependencies including dev tools
pip install -r requirements.txt
pip install -r requirements-dev.txt
pip install -e ".[dev,notebook]"
```

### 4. Verify Installation

```bash
# Check MLX installation
python -c "import mlx.core as mx; print(f'MLX version: {mx.__version__}')"

# Check package installation
python -c "import vjepa2_mlx; print('V-JEPA 2 MLX installed successfully')"
```

### 5. Download Pretrained Weights (Optional)

If you want to use pretrained models, you'll need to convert PyTorch weights to MLX format:

```bash
# Create weights directory
mkdir -p weights

# Convert weights using the provided script
# (Requires access to original PyTorch weights)
python -m vjepa2_mlx.convert_weights \
    --input /path/to/pytorch/weights.pth \
    --output weights/vitl_mlx.safetensors
```

## Troubleshooting

### MLX Installation Issues

If MLX installation fails, ensure you have the latest version:

```bash
pip install --upgrade mlx mlx-lm
```

### Video Loading Issues

If you encounter issues with video loading, ensure decord2 is properly installed:

```bash
pip install --upgrade decord2
```

### Memory Issues

If you encounter out-of-memory errors during training:

1. Reduce batch size in config file
2. Enable gradient accumulation
3. Use a smaller model variant

### Import Errors

If you get import errors after installation:

```bash
# Reinstall in editable mode
pip uninstall vjepa2-mlx
pip install -e .
```

## Development Setup

For contributors and developers:

```bash
# Install with all development dependencies
pip install -e ".[dev,notebook]"

# Install pre-commit hooks (optional)
pip install pre-commit
pre-commit install

# Run tests
pytest tests/

# Format code
black src/
isort src/
```

## Jupyter Notebook Setup

To use the provided notebooks:

```bash
# Install notebook dependencies
pip install -e ".[notebook]"

# Launch Jupyter
jupyter notebook notebooks/
```

## Updating

To update to the latest version:

```bash
# Pull latest changes
git pull origin main

# Reinstall package
pip install -e . --upgrade
```

## Uninstallation

To remove the package:

```bash
pip uninstall vjepa2-mlx
```

## Next Steps

After installation:

1. Check the [README.md](README.md) for usage examples
2. Explore the notebooks in `notebooks/`
3. Try the quick start training example
4. Read the configuration guide in `configs/`

## Support

For installation issues:
- Check the [GitHub Issues](https://github.com/facebookresearch/vjepa2-mlx/issues)
- Review the MLX documentation: https://ml-explore.github.io/mlx/
- Ensure your system meets all requirements
