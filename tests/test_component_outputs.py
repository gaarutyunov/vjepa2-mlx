"""
Component output tests for V-JEPA 2

These tests validate that individual components produce consistent outputs
and can serve as reference for Rust-Python comparison tests.
"""

import pytest
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from vjepa2_mlx.utils.modules import (
    MLP,
    SwiGLUFFN,
    Attention,
    RoPEAttention,
    Block,
    rotate_queries_or_keys,
)
from vjepa2_mlx.utils.patch_embed import PatchEmbed, PatchEmbed3D
from vjepa2_mlx.utils.pos_embs import get_1d_sincos_pos_embed, get_2d_sincos_pos_embed


class TestRotateQueriesOrKeys:
    """Test RoPE rotation function"""

    def test_rotation_shape(self):
        """Test that rotation preserves shape"""
        B, num_heads, N, D = 2, 12, 16, 64
        x = mx.random.normal((B, num_heads, N, D))
        pos = mx.arange(N)

        rotated = rotate_queries_or_keys(x, pos)

        assert rotated.shape == x.shape, f"Expected shape {x.shape}, got {rotated.shape}"

    def test_rotation_deterministic(self):
        """Test that rotation is deterministic"""
        B, num_heads, N, D = 2, 12, 16, 64
        x = mx.random.normal((B, num_heads, N, D))
        pos = mx.arange(N)

        rotated1 = rotate_queries_or_keys(x, pos)
        rotated2 = rotate_queries_or_keys(x, pos)

        mx.eval(rotated1, rotated2)
        assert mx.allclose(rotated1, rotated2), "Rotation should be deterministic"

    def test_rotation_different_positions(self):
        """Test that different positions produce different rotations"""
        B, num_heads, N, D = 2, 12, 16, 64
        x = mx.random.normal((B, num_heads, N, D))
        pos1 = mx.arange(N)
        pos2 = mx.arange(N) + 10  # Shift positions

        rotated1 = rotate_queries_or_keys(x, pos1)
        rotated2 = rotate_queries_or_keys(x, pos2)

        mx.eval(rotated1, rotated2)
        assert not mx.allclose(rotated1, rotated2), "Different positions should produce different rotations"


class TestMLP:
    """Test MLP module"""

    def test_mlp_forward_shape(self):
        """Test MLP output shape"""
        in_features = 768
        hidden_features = 3072
        batch_size, seq_len = 2, 16

        mlp = MLP(in_features, hidden_features)
        x = mx.random.normal((batch_size, seq_len, in_features))

        output = mlp(x)
        mx.eval(output)

        expected_shape = (batch_size, seq_len, in_features)
        assert output.shape == expected_shape, f"Expected shape {expected_shape}, got {output.shape}"

    def test_mlp_gelu_vs_silu(self):
        """Test that GELU and SiLU produce different outputs"""
        in_features = 768
        hidden_features = 3072
        x = mx.random.normal((2, 16, in_features))

        mlp_gelu = MLP(in_features, hidden_features, use_silu=False)
        mlp_silu = MLP(in_features, hidden_features, use_silu=True)

        output_gelu = mlp_gelu(x)
        output_silu = mlp_silu(x)

        mx.eval(output_gelu, output_silu)
        assert not mx.allclose(output_gelu, output_silu), "GELU and SiLU should produce different outputs"

    @pytest.mark.parametrize("in_features,hidden_features", [
        (768, 3072),
        (1024, 4096),
        (512, 2048),
    ])
    def test_mlp_various_dims(self, in_features, hidden_features):
        """Test MLP with various dimensions"""
        mlp = MLP(in_features, hidden_features)
        x = mx.random.normal((2, 16, in_features))

        output = mlp(x)
        mx.eval(output)

        assert output.shape == x.shape


class TestSwiGLUFFN:
    """Test SwiGLU FFN module"""

    def test_swiglu_forward_shape(self):
        """Test SwiGLU output shape"""
        in_features = 768
        hidden_features = 3072

        swiglu = SwiGLUFFN(in_features, hidden_features)
        x = mx.random.normal((2, 16, in_features))

        output = swiglu(x)
        mx.eval(output)

        assert output.shape == x.shape

    def test_swiglu_wide_silu(self):
        """Test wide_silu parameter effect"""
        in_features = 768
        hidden_features = 3072
        x = mx.random.normal((2, 16, in_features))

        swiglu_wide = SwiGLUFFN(in_features, hidden_features, wide_silu=True)
        swiglu_normal = SwiGLUFFN(in_features, hidden_features, wide_silu=False)

        output_wide = swiglu_wide(x)
        output_normal = swiglu_normal(x)

        mx.eval(output_wide, output_normal)
        # Should produce different outputs due to different hidden dimensions
        assert not mx.allclose(output_wide, output_normal)


class TestAttention:
    """Test Attention module"""

    def test_attention_forward_shape(self):
        """Test attention output shape"""
        dim = 768
        num_heads = 12

        attn = Attention(dim, num_heads)
        x = mx.random.normal((2, 16, dim))

        output = attn(x)
        mx.eval(output)

        assert output.shape == x.shape

    def test_attention_with_mask(self):
        """Test attention with mask"""
        dim = 768
        num_heads = 12

        attn = Attention(dim, num_heads)
        x = mx.random.normal((2, 16, dim))

        # Create attention mask
        attn_mask = mx.random.uniform(0, 1, (16, 16))
        attn_mask = mx.where(attn_mask < 0.5, -1e9, 0.0)

        output = attn(x, attn_mask=attn_mask)
        mx.eval(output)

        assert output.shape == x.shape

    def test_attention_causal(self):
        """Test causal attention"""
        dim = 768
        num_heads = 12

        attn_causal = Attention(dim, num_heads, is_causal=True)
        attn_normal = Attention(dim, num_heads, is_causal=False)

        x = mx.random.normal((2, 16, dim))

        output_causal = attn_causal(x)
        output_normal = attn_normal(x)

        mx.eval(output_causal, output_normal)
        # Causal and normal should produce different outputs
        assert not mx.allclose(output_causal, output_normal)


class TestRoPEAttention:
    """Test RoPE Attention module"""

    def test_rope_attention_forward_shape(self):
        """Test RoPE attention output shape"""
        dim = 768
        num_heads = 12
        grid_size = 14

        attn = RoPEAttention(dim, num_heads, grid_size=grid_size)
        x = mx.random.normal((2, 16, dim))

        output = attn(x)
        mx.eval(output)

        assert output.shape == x.shape

    def test_rope_attention_with_patches(self):
        """Test RoPE attention with explicit patch dimensions"""
        dim = 768
        num_heads = 12
        grid_size = 14

        attn = RoPEAttention(dim, num_heads, grid_size=grid_size)

        # 2 frames, 7x7 patches per frame = 98 tokens
        N = 2 * 7 * 7
        x = mx.random.normal((1, N, dim))

        output = attn(x, H_patches=7, W_patches=7)
        mx.eval(output)

        assert output.shape == x.shape

    def test_rope_vs_standard_attention(self):
        """Test that RoPE and standard attention produce different outputs"""
        dim = 768
        num_heads = 12

        rope_attn = RoPEAttention(dim, num_heads, grid_size=14)
        std_attn = Attention(dim, num_heads)

        x = mx.random.normal((2, 16, dim))

        output_rope = rope_attn(x)
        output_std = std_attn(x)

        mx.eval(output_rope, output_std)
        # Should produce different outputs
        assert not mx.allclose(output_rope, output_std, atol=1e-3)


class TestBlock:
    """Test Transformer Block module"""

    def test_block_forward_shape(self):
        """Test block output shape"""
        dim = 768
        num_heads = 12

        block = Block(dim, num_heads)
        x = mx.random.normal((2, 16, dim))

        output = block(x)
        mx.eval(output)

        assert output.shape == x.shape

    def test_block_residual(self):
        """Test that block implements residual connections"""
        dim = 768
        num_heads = 12

        block = Block(dim, num_heads, drop=0.0, attn_drop=0.0, drop_path=0.0)
        x = mx.random.normal((2, 16, dim))

        output = block(x)
        mx.eval(output, x)

        # Output should not equal input (transformation happened)
        assert not mx.allclose(output, x)

        # But they should be in similar range (residual helps)
        assert mx.abs(mx.mean(output) - mx.mean(x)) < 1.0

    @pytest.mark.parametrize("use_rope", [True, False])
    def test_block_with_rope(self, use_rope):
        """Test block with and without RoPE"""
        dim = 768
        num_heads = 12
        grid_size = 14

        block = Block(dim, num_heads, use_rope=use_rope, grid_size=grid_size)
        x = mx.random.normal((2, 16, dim))

        output = block(x)
        mx.eval(output)

        assert output.shape == x.shape

    @pytest.mark.parametrize("use_silu", [True, False])
    def test_block_with_silu(self, use_silu):
        """Test block with SwiGLU (use_silu=True) vs MLP"""
        dim = 768
        num_heads = 12

        block = Block(dim, num_heads, use_silu=use_silu)
        x = mx.random.normal((2, 16, dim))

        output = block(x)
        mx.eval(output)

        assert output.shape == x.shape


class TestPatchEmbed:
    """Test Patch Embedding modules"""

    def test_patch_embed_2d_shape(self):
        """Test 2D patch embedding output shape"""
        img_size = 224
        patch_size = 16
        in_chans = 3
        embed_dim = 768

        patch_embed = PatchEmbed(patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        x = mx.random.normal((2, in_chans, img_size, img_size))

        output = patch_embed(x)
        mx.eval(output)

        # Expected: (B, num_patches, embed_dim)
        num_patches = (img_size // patch_size) ** 2
        expected_shape = (2, num_patches, embed_dim)

        assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"

    def test_patch_embed_3d_shape(self):
        """Test 3D patch embedding output shape"""
        img_size = 224
        patch_size = 16
        tubelet_size = 2
        in_chans = 3
        embed_dim = 768

        num_frames = 8

        patch_embed = PatchEmbed3D(patch_size=patch_size, tubelet_size=tubelet_size, in_chans=in_chans, embed_dim=embed_dim)
        # PatchEmbed3D expects (B, T, H, W, C) format
        x = mx.random.normal((1, num_frames, img_size, img_size, in_chans))

        output = patch_embed(x)
        mx.eval(output)

        # Expected: (B, num_patches_total, embed_dim)
        num_temporal_patches = num_frames // tubelet_size
        num_spatial_patches_per_frame = (img_size // patch_size) ** 2
        num_patches_total = num_temporal_patches * num_spatial_patches_per_frame

        expected_shape = (1, num_patches_total, embed_dim)

        assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"


class TestPosEmbs:
    """Test positional embedding functions"""

    def test_1d_sincos_shape(self):
        """Test 1D sincos positional embedding shape"""
        embed_dim = 768
        length = 100

        pos_embed = get_1d_sincos_pos_embed(embed_dim, length)

        assert pos_embed.shape == (length, embed_dim)

    def test_2d_sincos_shape(self):
        """Test 2D sincos positional embedding shape"""
        embed_dim = 768
        grid_size = 14

        pos_embed = get_2d_sincos_pos_embed(embed_dim, grid_size)

        num_patches = grid_size * grid_size
        assert pos_embed.shape == (num_patches, embed_dim)

    def test_1d_sincos_different_lengths(self):
        """Test that different lengths produce different embeddings"""
        embed_dim = 768

        pos_embed_100 = get_1d_sincos_pos_embed(embed_dim, 100)
        pos_embed_50 = get_1d_sincos_pos_embed(embed_dim, 50)

        # First 50 positions should be similar (these are numpy arrays)
        import numpy as np
        assert np.allclose(pos_embed_100[:50], pos_embed_50, atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
