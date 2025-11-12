#!/bin/bash
# Setup script for testing environment

set -e

echo "Setting up V-JEPA 2 MLX testing environment..."

# Check if we're in the right directory
if [ ! -f "pyproject.toml" ]; then
    echo "Error: Please run this script from the vjepa2-mlx root directory"
    exit 1
fi

# Install test dependencies
echo ""
echo "Installing test dependencies..."
pip install -r requirements-test.txt

# Install the package in editable mode
echo ""
echo "Installing vjepa2-mlx in editable mode..."
pip install -e .

# Check if vjepa2 repo exists, if not clone it
VJEPA2_DIR="../vjepa2"
if [ ! -d "$VJEPA2_DIR" ]; then
    echo ""
    echo "Cloning vjepa2 repository for comparison tests..."
    cd ..
    git clone https://github.com/facebookresearch/vjepa2.git
    cd vjepa2-mlx
else
    echo ""
    echo "vjepa2 repository already exists at $VJEPA2_DIR"
fi

# Install vjepa2
echo ""
echo "Installing vjepa2 repository..."
cd "$VJEPA2_DIR"
pip install -e .
cd - > /dev/null

echo ""
echo "✓ Test environment setup complete!"
echo ""
echo "You can now run tests with:"
echo "  pytest tests/"
echo "  pytest tests/test_model_comparison.py -v"
echo ""
echo "Note: Model weights will be downloaded automatically on first test run."
