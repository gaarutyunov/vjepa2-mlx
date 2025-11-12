# Changelog

All notable changes to the V-JEPA 2 MLX project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.1] - 2025-11-12

### Added
- Initial MLX implementation of V-JEPA 2 models
- Vision Transformer (ViT) with 3D patch embedding for video input
- Attentive classifier for video action recognition
- SSv2 classifier training script with frozen encoder
- Training configuration system with YAML support
- Interactive Jupyter notebooks for demonstrations
- Pretrained weight conversion utilities
- Comprehensive documentation and installation guide
- Support for gradient accumulation for memory efficiency
- Weights & Biases integration for experiment tracking
- Training scripts with sensible defaults

### Features
- MLX-optimized models for Apple Silicon (M1/M2/M3)
- Frozen encoder fine-tuning for efficient transfer learning
- Something-Something-v2 action recognition training pipeline
- Configurable training hyperparameters
- Checkpoint saving and resuming
- Learning rate scheduling with cosine decay and warmup
- Top-1 and Top-5 accuracy metrics

### Documentation
- README with quick start guide
- Detailed installation instructions (INSTALL.md)
- Training configuration examples
- Notebook tutorials for model usage

[Unreleased]: https://github.com/facebookresearch/vjepa2-mlx/compare/v0.0.1...HEAD
[0.0.1]: https://github.com/facebookresearch/vjepa2-mlx/releases/tag/v0.0.1
