# V-JEPA 2 MLX

MLX implementation of V-JEPA 2 (Video Joint-Embedding Predictive Architecture) for Apple Silicon.

This repository contains the MLX-optimized version of V-JEPA 2, designed to run efficiently on Apple Silicon (M1/M2/M3) using the MLX framework.

## Features

- **MLX-optimized models**: Native implementation using Apple's MLX framework for maximum performance on Apple Silicon
- **Video understanding**: Pretrained vision transformers for video representation learning
- **SSv2 classifier training**: Training pipeline for Something-Something-v2 action recognition
- **Frozen encoder fine-tuning**: Efficient classifier training with frozen pretrained encoders
- **Notebook examples**: Interactive Jupyter notebooks for experimentation

## Requirements

- Apple Silicon Mac (M1/M2/M3 or later)
- macOS 13.0 or later
- Python 3.11 or later
- MLX 0.20.0 or later

## Installation

### From source

```bash
# Clone the repository
git clone https://github.com/facebookresearch/vjepa2-mlx.git
cd vjepa2-mlx

# Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Install the package
pip install -e .

# For development with additional tools
pip install -e ".[dev]"

# For notebook support
pip install -e ".[notebook]"

# For LeRobot dataset support
pip install -e ".[lerobot]"

# For DROID dataset support
pip install -e ".[droid]"

# For all dataset formats
pip install -e ".[datasets]"
```

### Quick install

```bash
pip install -r requirements.txt
pip install -e .

# Optional: Install dataset adapters
pip install -r requirements-lerobot.txt  # For LeRobot datasets
pip install -r requirements-droid.txt     # For DROID datasets
```

## Quick Start

### 1. Download Pretrained Weights

Download the MLX-converted pretrained V-JEPA 2 weights from the main repository:

```bash
# Create weights directory
mkdir -p weights

# Download ViT-Large MLX weights
# (You'll need to convert PyTorch weights using the provided conversion script)
```

### 2. Download Something-Something-v2 Dataset

The SSv2 dataset is required for training. Follow the [Dataset Setup Guide](INSTALL.md#dataset-setup) in INSTALL.md for detailed instructions:

1. **Register**: Visit [Qualcomm AI Datasets](https://developer.qualcomm.com/software/ai-datasets/something-something)
2. **Download**: ~220GB of videos (~220,847 .webm files)
3. **Extract**: Unpack videos and organize labels
4. **Verify**: Ensure proper directory structure

Expected structure:
```
videos/
├── 20bn-something-something-v2/  # ~220,847 video files
└── labels/                       # train.json, validation.json, labels.json
```

See [INSTALL.md](INSTALL.md#downloading-something-something-v2-dataset) for complete download and setup instructions.

### 3. Training SSv2 Classifier

Train a video action classifier on Something-Something-v2:

```bash
python train_ssv2_classifier.py \
    --videos-dir videos/20bn-something-something-v2 \
    --labels-dir videos/labels \
    --pretrained-weights weights/vitl_mlx.safetensors \
    --output-dir output_ssv2_classifier \
    --batch-size 4 \
    --num-epochs 10 \
    --use-wandb
```

Or use the config file:

```bash
python train_ssv2_classifier.py --config configs/train/ssv2_classifier_default.yaml
```

**Quick test with subset**:
```bash
python train_ssv2_classifier.py \
    --videos-dir videos/20bn-something-something-v2 \
    --labels-dir videos/labels \
    --pretrained-weights weights/vitl_mlx.safetensors \
    --subset-size 1000 \
    --num-epochs 2
```

See [INSTALL.md](INSTALL.md#fine-tuning-the-model) for detailed fine-tuning instructions and configuration options.

### 4. Interactive Notebooks

Explore the examples in Jupyter notebooks:

```bash
jupyter notebook notebooks/vjepa2_mlx_demo.ipynb
```

## Testing

### Local Testing with Docker

Test the code in an environment that matches GitHub Actions CI:

```bash
# Build the Docker image
./scripts/docker_test.sh build

# Run all tests
./scripts/docker_test.sh test

# Open interactive shell for debugging
./scripts/docker_test.sh shell
```

See [DOCKER.md](DOCKER.md) for detailed Docker testing documentation.

### Native Testing

```bash
# Install test dependencies
pip install -r requirements-test.txt

# Run tests
pytest tests/
```

See [tests/README.md](tests/README.md) for more testing documentation.

## Repository Structure

```
vjepa2-mlx/
├── src/
│   └── vjepa2_mlx/           # Main package
│       ├── models/           # Model implementations
│       │   ├── vision_transformer.py
│       │   ├── attentive_pooler.py
│       │   ├── predictor.py
│       │   └── ac_predictor.py
│       ├── datasets/         # Dataset adapters
│       │   ├── droid_adapter.py
│       │   └── lerobot_adapter.py
│       └── utils/            # Utility modules
│           ├── modules.py
│           ├── patch_embed.py
│           └── pos_embs.py
├── configs/                  # Configuration files
│   └── train/               # Training configs
│       └── ssv2_classifier_default.yaml
├── notebooks/               # Jupyter notebooks
│   ├── vjepa2_mlx_demo.ipynb
│   └── ssv2_classifier_training_mlx.ipynb
├── tests/                   # Unit tests
├── scripts/                 # Utility scripts
│   ├── train_ssv2.sh       # SSv2 classifier training script
│   ├── train_action.sh     # Universal action training script
│   └── examples/           # Training examples
│       ├── train_pusht.sh
│       └── train_droid_example.sh
├── train_ssv2_classifier.py   # SSv2 classifier training
├── train_action_universal.py  # Universal action-conditioned training
├── requirements.txt           # Package dependencies
├── requirements-dev.txt     # Development dependencies
├── pyproject.toml          # Project metadata
└── setup.py                # Setup script
```

## Models

### Vision Transformer (ViT)

The core encoder is a Vision Transformer adapted for video input:

- **ViT-Large/16**: 24 layers, 1024 hidden dim, 16 attention heads
- **3D Patch Embedding**: Tubelet size 2 for temporal dimension
- **RoPE**: Rotary position embeddings for better spatial understanding
- **Frozen Encoder**: Pretrained weights are frozen during classifier training

### Attentive Classifier

A lightweight classifier head with attention pooling:

- Learns to attend to relevant spatiotemporal features
- Efficient training with frozen encoder
- Suitable for action recognition tasks

### Action-Conditioned Predictor

A transformer-based predictor for robotics applications:

- Predicts future visual representations from current observations and actions
- Uses robot actions and states as conditioning signals
- Optional camera extrinsics encoding
- Causal attention for autoregressive prediction
- Trained on DROID robotics dataset

## Training

### SSv2 Action Recognition

Train a video action classifier on Something-Something-v2 dataset. See detailed instructions in the Quick Start section above.

### Action-Conditioned Training (Universal Script)

Train action-conditioned predictors on **multiple robotics dataset formats** using a unified training script:

**Quick Start - LeRobot Dataset**:
```bash
# Install LeRobot (optional, required for LeRobot datasets)
pip install lerobot

# Train on PushT dataset from HuggingFace Hub
DATASET_TYPE=lerobot \
REPO_ID="lerobot/pusht" \
ENCODER_CHECKPOINT="weights/vjepa2_vitl.npz" \
./scripts/train_action.sh

# Or train on a local dataset folder
DATASET_TYPE=lerobot \
REPO_ID="./data/my-recorded-dataset" \
ENCODER_CHECKPOINT="weights/vjepa2_vitl.npz" \
./scripts/train_action.sh

# Or use example script
./scripts/examples/train_pusht.sh
```

**Quick Start - DROID Dataset**:
```bash
# Train on DROID robotics dataset
DATASET_TYPE=droid \
TRAIN_FILE="data/droid/train_trajectories.txt" \
DATA_DIR="data/droid" \
ENCODER_CHECKPOINT="weights/vjepa2_vitl.npz" \
./scripts/train_action.sh

# Or use example script
./scripts/examples/train_droid_example.sh
```

**Manual Execution**:
```bash
# LeRobot (Hub dataset)
python train_action_universal.py \
    --dataset-type lerobot \
    --repo-id lerobot/pusht \
    --encoder-checkpoint weights/vjepa2_vitl.npz \
    --batch-size 4 \
    --num-epochs 50 \
    --output-dir output_pusht

# LeRobot (Local dataset folder)
python train_action_universal.py \
    --dataset-type lerobot \
    --repo-id ./data/my-recorded-dataset \
    --encoder-checkpoint weights/vjepa2_vitl.npz \
    --batch-size 4 \
    --num-epochs 50 \
    --output-dir output_pusht

# DROID
python train_action_universal.py \
    --dataset-type droid \
    --train-file droid_train.txt \
    --data-dir /path/to/droid_data \
    --encoder-checkpoint weights/vjepa2_vitl.npz \
    --batch-size 4 \
    --num-epochs 100 \
    --use-extrinsics
```

**Key Features:**
- **Unified interface** for multiple dataset formats (DROID, LeRobot)
- **Frozen encoder** with trainable action-conditioned predictor
- Predicts future visual features from observations + actions
- Camera extrinsics and frame transformations
- Causal attention for autoregressive prediction
- Automatic action computation from states
- Episode-based train/val splits (LeRobot)
- Multi-camera support

**Supported Datasets:**
- **DROID**: Original robotics dataset with H5PY trajectories and MP4 videos
- **LeRobot**: All v3.0 datasets from HuggingFace Hub (PushT, ALOHA, custom recordings)

See detailed documentation:
- [Dataset Adapters Guide](docs/DATASETS.md) - Comprehensive guide for DROID and LeRobot datasets

### Configuration

Edit `configs/train/ssv2_classifier_default.yaml` to customize:

- Dataset paths
- Model architecture (frames, resolution, etc.)
- Training hyperparameters (batch size, learning rate, epochs)
- Weights & Biases logging
- Output directory and checkpointing

### Command Line Arguments

```bash
python train_ssv2_classifier.py --help
```

Key arguments:
- `--videos-dir`: Path to video files
- `--labels-dir`: Path to label JSON files
- `--pretrained-weights`: Path to pretrained encoder weights
- `--batch-size`: Training batch size (default: 4)
- `--num-epochs`: Number of training epochs (default: 10)
- `--learning-rate`: Learning rate (default: 1e-3)
- `--use-wandb`: Enable Weights & Biases logging
- `--output-dir`: Output directory for checkpoints
- `--resume-from`: Resume from checkpoint

### Gradient Accumulation

For larger effective batch sizes on limited memory:

```bash
python train_ssv2_classifier.py \
    --batch-size 2 \
    --gradient-accumulation-steps 4  # Effective batch size = 8
```

## Performance

MLX provides significant performance benefits on Apple Silicon:

- **Memory Efficiency**: Unified memory architecture reduces overhead
- **Native Optimization**: Hardware-accelerated operations
- **Energy Efficiency**: Lower power consumption compared to external GPUs

Typical training speeds on M2 Max (64GB):
- ViT-Large/16: ~2-3 samples/sec with batch size 4
- Memory usage: ~8-12GB during training

## Converting PyTorch Weights

To convert pretrained PyTorch weights to MLX format:

```python
from vjepa2_mlx.convert_weights import convert_state_dict
import mlx.core as mx

# Load PyTorch weights
torch_weights = torch.load('vjepa2_vitl.pth')

# Convert to MLX
mlx_weights = convert_state_dict(torch_weights)

# Save
mx.save_safetensors('vitl_mlx.safetensors', mlx_weights)
```

## Citation

If you use this code, please cite the original V-JEPA 2 paper:

```bibtex
@article{vjepa2,
  title={V-JEPA 2: Video Joint-Embedding Predictive Architecture},
  author={Facebook Research},
  journal={arXiv preprint},
  year={2024}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Original V-JEPA 2 implementation by Facebook Research
- MLX framework by Apple
- Something-Something-v2 dataset by TwentyBN

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Support

For issues and questions:
- Open an issue on GitHub
- Check the main V-JEPA 2 repository for general questions
- Refer to MLX documentation for framework-specific questions
