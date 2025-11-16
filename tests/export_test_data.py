#!/usr/bin/env python3
"""
Export test data from Python implementation for cross-language testing.
This script generates inputs and expected outputs from Python components
that will be used to verify the Swift implementation.
"""

import os
import json
import numpy as np
import mlx.core as mx
from pathlib import Path

from vjepa2_mlx.utils.pos_embs import (
    get_1d_sincos_pos_embed,
    get_2d_sincos_pos_embed,
    get_3d_sincos_pos_embed,
)
from vjepa2_mlx.utils.patch_embed import PatchEmbed, PatchEmbed3D
from vjepa2_mlx.utils.modules import MLP, Attention, Block, RoPEAttention
from vjepa2_mlx.models.vision_transformer import VisionTransformer
from vjepa2_mlx.models.attentive_pooler import AttentivePooler, AttentiveClassifier


def save_array(arr, filepath):
    """Save MLX array as numpy array"""
    if isinstance(arr, mx.array):
        arr = np.array(arr)
    np.save(filepath, arr)


def save_test_case(name, inputs, outputs, test_dir):
    """Save a test case with inputs and expected outputs"""
    case_dir = test_dir / name
    case_dir.mkdir(parents=True, exist_ok=True)

    # Save inputs
    for key, value in inputs.items():
        save_array(value, case_dir / f"input_{key}.npy")

    # Save outputs
    for key, value in outputs.items():
        save_array(value, case_dir / f"output_{key}.npy")

    # Save metadata
    metadata = {
        "name": name,
        "inputs": list(inputs.keys()),
        "outputs": list(outputs.keys()),
    }
    with open(case_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved test case: {name}")


def generate_positional_embedding_tests(test_dir):
    """Generate test cases for positional embeddings"""
    print("\n=== Generating Positional Embedding Tests ===")

    # Test 1D sin-cos embeddings
    embed_dim = 128
    grid_size = 14
    output_1d = get_1d_sincos_pos_embed(embed_dim, grid_size, cls_token=False)
    save_test_case(
        "pos_embed_1d",
        {"embed_dim": np.array(embed_dim), "grid_size": np.array(grid_size)},
        {"pos_embed": output_1d},
        test_dir,
    )

    # Test 2D sin-cos embeddings
    output_2d = get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False)
    save_test_case(
        "pos_embed_2d",
        {"embed_dim": np.array(embed_dim), "grid_size": np.array(grid_size)},
        {"pos_embed": output_2d},
        test_dir,
    )

    # Test 3D sin-cos embeddings
    grid_depth = 8
    output_3d = get_3d_sincos_pos_embed(embed_dim, grid_size, grid_depth, cls_token=False, uniform_power=False)
    save_test_case(
        "pos_embed_3d",
        {
            "embed_dim": np.array(embed_dim),
            "grid_size": np.array(grid_size),
            "grid_depth": np.array(grid_depth),
        },
        {"pos_embed": output_3d},
        test_dir,
    )


def generate_patch_embed_tests(test_dir):
    """Generate test cases for patch embedding"""
    print("\n=== Generating Patch Embed Tests ===")

    # Test 2D patch embedding
    patch_size = 16
    embed_dim = 768
    patch_embed_2d = PatchEmbed(patch_size=patch_size, in_chans=3, embed_dim=embed_dim)

    # Create random input image
    mx.random.seed(42)
    input_image = mx.random.normal((2, 224, 224, 3))  # (B, H, W, C)
    output_2d = patch_embed_2d(input_image)

    save_test_case(
        "patch_embed_2d",
        {"image": input_image, "patch_size": np.array(patch_size), "embed_dim": np.array(embed_dim)},
        {"patches": output_2d},
        test_dir,
    )

    # Test 3D patch embedding
    tubelet_size = 2
    patch_embed_3d = PatchEmbed3D(
        patch_size=patch_size, tubelet_size=tubelet_size, in_chans=3, embed_dim=embed_dim
    )

    # Create random input video
    input_video = mx.random.normal((2, 16, 224, 224, 3))  # (B, T, H, W, C)
    output_3d = patch_embed_3d(input_video)

    save_test_case(
        "patch_embed_3d",
        {
            "video": input_video,
            "patch_size": np.array(patch_size),
            "tubelet_size": np.array(tubelet_size),
            "embed_dim": np.array(embed_dim),
        },
        {"patches": output_3d},
        test_dir,
    )


def generate_mlp_tests(test_dir):
    """Generate test cases for MLP"""
    print("\n=== Generating MLP Tests ===")

    in_features = 768
    hidden_features = 3072
    mx.random.seed(42)

    # Test standard MLP
    mlp = MLP(in_features=in_features, hidden_features=hidden_features, use_silu=False)
    input_x = mx.random.normal((4, 196, in_features))
    output = mlp(input_x)

    save_test_case(
        "mlp_standard",
        {"x": input_x, "in_features": np.array(in_features), "hidden_features": np.array(hidden_features)},
        {"output": output},
        test_dir,
    )


def generate_attention_tests(test_dir):
    """Generate test cases for Attention"""
    print("\n=== Generating Attention Tests ===")

    dim = 768
    num_heads = 12
    mx.random.seed(42)

    # Test standard attention
    attn = Attention(dim=dim, num_heads=num_heads, qkv_bias=True)
    input_x = mx.random.normal((2, 196, dim))
    output = attn(input_x)

    save_test_case(
        "attention_standard",
        {"x": input_x, "dim": np.array(dim), "num_heads": np.array(num_heads)},
        {"output": output},
        test_dir,
    )

    # Test RoPE attention
    rope_attn = RoPEAttention(dim=dim, num_heads=num_heads, grid_size=14, qkv_bias=True)
    output_rope = rope_attn(input_x, T=1, H_patches=14, W_patches=14)

    save_test_case(
        "attention_rope",
        {
            "x": input_x,
            "dim": np.array(dim),
            "num_heads": np.array(num_heads),
            "grid_size": np.array(14),
        },
        {"output": output_rope},
        test_dir,
    )


def generate_block_tests(test_dir):
    """Generate test cases for Transformer Block"""
    print("\n=== Generating Block Tests ===")

    dim = 768
    num_heads = 12
    mx.random.seed(42)

    # Test standard block
    block = Block(dim=dim, num_heads=num_heads, mlp_ratio=4.0, qkv_bias=True, use_rope=False)
    input_x = mx.random.normal((2, 196, dim))
    output = block(input_x)

    save_test_case(
        "block_standard",
        {"x": input_x, "dim": np.array(dim), "num_heads": np.array(num_heads)},
        {"output": output},
        test_dir,
    )


def generate_vision_transformer_tests(test_dir):
    """Generate test cases for Vision Transformer"""
    print("\n=== Generating Vision Transformer Tests ===")

    mx.random.seed(42)

    # Test image input
    vit_img = VisionTransformer(
        img_size=(224, 224),
        patch_size=16,
        num_frames=1,
        embed_dim=768,
        depth=12,
        num_heads=12,
        use_rope=False,
    )
    input_image = mx.random.normal((1, 224, 224, 3))
    output_img = vit_img(input_image)

    save_test_case(
        "vit_image",
        {"image": input_image},
        {"output": output_img},
        test_dir,
    )

    # Test video input
    vit_video = VisionTransformer(
        img_size=(224, 224),
        patch_size=16,
        num_frames=16,
        tubelet_size=2,
        embed_dim=768,
        depth=12,
        num_heads=12,
        use_rope=False,
    )
    input_video = mx.random.normal((1, 16, 224, 224, 3))
    output_video = vit_video(input_video)

    save_test_case(
        "vit_video",
        {"video": input_video},
        {"output": output_video},
        test_dir,
    )


def generate_attentive_classifier_tests(test_dir):
    """Generate test cases for Attentive Classifier"""
    print("\n=== Generating Attentive Classifier Tests ===")

    embed_dim = 768
    num_classes = 174
    mx.random.seed(42)

    classifier = AttentiveClassifier(
        embed_dim=embed_dim,
        num_heads=12,
        depth=1,
        num_classes=num_classes,
    )
    input_tokens = mx.random.normal((4, 1568, embed_dim))  # (B, N, embed_dim)
    output = classifier(input_tokens)

    save_test_case(
        "attentive_classifier",
        {"tokens": input_tokens, "embed_dim": np.array(embed_dim), "num_classes": np.array(num_classes)},
        {"logits": output},
        test_dir,
    )


def main():
    # Create test data directory
    test_dir = Path(__file__).parent.parent / "swift" / "CrossLanguageTests" / "TestData"
    test_dir.mkdir(parents=True, exist_ok=True)

    print(f"Exporting test data to: {test_dir}")

    # Generate all test cases
    generate_positional_embedding_tests(test_dir)
    generate_patch_embed_tests(test_dir)
    generate_mlp_tests(test_dir)
    generate_attention_tests(test_dir)
    generate_block_tests(test_dir)
    generate_vision_transformer_tests(test_dir)
    generate_attentive_classifier_tests(test_dir)

    print("\n=== Test data export complete! ===")
    print(f"Total test cases: {len(list(test_dir.iterdir()))}")


if __name__ == "__main__":
    main()
