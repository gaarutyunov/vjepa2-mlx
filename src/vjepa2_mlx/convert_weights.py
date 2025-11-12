#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Utility script to convert PyTorch model weights to MLX format.

Usage:
    python convert_torch_to_mlx.py --input model.pth --output model.npz --model-type vision_transformer
"""

import argparse
import torch
import mlx.core as mx
import numpy as np
from pathlib import Path


def convert_tensor(torch_tensor):
    """Convert a PyTorch tensor to MLX array via numpy"""
    return mx.array(torch_tensor.cpu().numpy())


def convert_state_dict(torch_state_dict):
    """Convert PyTorch state dict to MLX-compatible format"""
    mlx_state_dict = {}
    
    for key, value in torch_state_dict.items():
        if isinstance(value, torch.Tensor):
            # Remove common prefixes
            clean_key = key.replace('module.', '').replace('backbone.', '')
            
            # Convert tensor to numpy first
            np_array = value.cpu().numpy()
            
            # Handle Conv3d weights: PyTorch (O, I, D, H, W) -> MLX (O, D, H, W, I)
            if 'proj.weight' in clean_key and np_array.ndim == 5:
                # Transpose from (out_channels, in_channels, depth, height, width)
                # to (out_channels, depth, height, width, in_channels)
                np_array = np_array.transpose(0, 2, 3, 4, 1)
                print(f"  Transposed Conv3d weight {key}: {value.shape} -> {np_array.shape}")
            
            # Convert to MLX array
            mlx_state_dict[clean_key] = mx.array(np_array)
        # Skip non-tensor values to avoid compatibility issues
    
    return mlx_state_dict


def load_pytorch_model(checkpoint_path):
    """Load PyTorch checkpoint"""
    print(f"Loading PyTorch checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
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
    
    return state_dict


def save_mlx_weights(mlx_state_dict, output_path):
    """Save MLX-compatible weights using mx.save"""
    print(f"Saving MLX weights to {output_path}")
    mx.save_safetensors(output_path, mlx_state_dict)
    print(f"Successfully saved {len(mlx_state_dict)} parameters")


def main():
    parser = argparse.ArgumentParser(description='Convert PyTorch model to MLX format')
    parser.add_argument('--input', type=str, required=True, help='Path to PyTorch checkpoint (.pth or .pt)')
    parser.add_argument('--output', type=str, required=True, help='Path to output MLX weights (.npz)')
    parser.add_argument('--model-type', type=str, default='vision_transformer',
                        choices=['vision_transformer', 'predictor', 'ac_predictor'],
                        help='Type of model being converted')
    
    args = parser.parse_args()
    
    # Load PyTorch checkpoint
    torch_state_dict = load_pytorch_model(args.input)
    
    # Convert to MLX format
    mlx_state_dict = convert_state_dict(torch_state_dict)
    
    # Save MLX weights
    save_mlx_weights(mlx_state_dict, args.output)
    
    print("\nConversion complete!")
    print(f"Model type: {args.model_type}")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")


if __name__ == '__main__':
    main()
