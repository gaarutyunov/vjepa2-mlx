# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
V-JEPA 2 MLX - MLX implementation for Apple Silicon.

This package provides MLX-optimized versions of the V-JEPA2 models,
enabling efficient training and inference on Apple M1/M2/M3 chips.
"""

__version__ = "0.0.1"

from vjepa2_mlx.models.vision_transformer import VisionTransformer
from vjepa2_mlx.models.predictor import VisionTransformerPredictor
from vjepa2_mlx.models.ac_predictor import VisionTransformerPredictorAC
from vjepa2_mlx.models.attentive_pooler import AttentiveClassifier

__all__ = [
    'VisionTransformer',
    'VisionTransformerPredictor',
    'VisionTransformerPredictorAC',
    'AttentiveClassifier',
]
