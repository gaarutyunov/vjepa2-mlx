# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import mlx.core as mx
import mlx.nn as nn


def rotate_queries_or_keys(x, pos):
    """
    Apply RoPE rotation to queries or keys
    x: (B, num_heads, N, D)
    pos: (..., N) position indices
    """
    B, num_heads, N, D = x.shape
    assert D % 2 == 0, "Embedding dimension must be a multiple of 2 for block matrix rotation"

    # Compute angle for each position
    omega = mx.arange(D // 2, dtype=x.dtype)
    omega = omega / (D / 2.0)
    omega = 1.0 / (10000 ** omega)  # (D/2,)
    
    # Expand pos to match batch and num_heads
    if pos.ndim == 1:
        pos = pos[None, None, :, None]  # (1, 1, N, 1)
    elif pos.ndim == 3:
        pos = pos[:, :, :, None]  # (B, num_heads, N, 1)
    
    freq = pos * omega  # Broadcasting to (..., N, D/2)

    # Build rotation matrix and apply
    emb_sin = mx.sin(freq)  # (..., N, D/2)
    emb_cos = mx.cos(freq)  # (..., N, D/2)
    
    # Duplicate frequencies to match PyTorch's buggy but pretrained behavior
    # NOTE: This replicates the bug in the original implementation where frequencies are 
    # duplicated across the vector pair. The correct implementation would use repeat_interleave.
    # However, we must match the pretrained weights which were trained with this bug.
    # PyTorch uses: emb_sin.squeeze(-1).repeat(1, 1, 1, 2)
    # This is equivalent to tiling along the last dimension
    emb_sin = mx.tile(emb_sin, (1, 1, 1, 2))  # (..., N, D)
    emb_cos = mx.tile(emb_cos, (1, 1, 1, 2))  # (..., N, D)

    # Reshape x for rotation
    y = x.reshape(*x.shape[:-1], -1, 2)
    y1, y2 = y[..., 0], y[..., 1]
    y_rot = mx.stack([-y2, y1], axis=-1).reshape(x.shape)
    
    return (x * emb_cos) + (y_rot * emb_sin)


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, use_silu=False, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.SiLU() if use_silu else nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = drop

    def __call__(self, x):
        x = self.fc1(x)
        x = self.act(x)
        if self.drop > 0 and self.training:
            # Apply dropout during training
            mask = mx.random.bernoulli(1 - self.drop, x.shape)
            x = x * mask / (1 - self.drop)
        x = self.fc2(x)
        if self.drop > 0 and self.training:
            mask = mx.random.bernoulli(1 - self.drop, x.shape)
            x = x * mask / (1 - self.drop)
        return x


class SwiGLUFFN(nn.Module):
    def __init__(
        self, in_features, hidden_features=None, out_features=None, use_silu=True, drop=0.0, wide_silu=True
    ):
        super().__init__()
        out_features = out_features or in_features
        swiglu_hidden_features = hidden_features = hidden_features or in_features
        if wide_silu:
            swiglu_hidden_features = int(2 * hidden_features / 3)
            align_as = 8
            swiglu_hidden_features = (swiglu_hidden_features + align_as - 1) // align_as * align_as
        self.fc1 = nn.Linear(in_features, swiglu_hidden_features)
        self.fc2 = nn.Linear(in_features, swiglu_hidden_features)
        self.fc3 = nn.Linear(swiglu_hidden_features, out_features)

    def __call__(self, x):
        x1 = self.fc1(x)
        x2 = self.fc2(x)
        hidden = nn.silu(x1) * x2
        return self.fc3(hidden)


class RoPEAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        grid_size=14,
        is_causal=False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop_prob = proj_drop
        
        # RoPE dimensions
        self.d_dim = int(2 * ((head_dim // 3) // 2))
        self.h_dim = int(2 * ((head_dim // 3) // 2))
        self.w_dim = int(2 * ((head_dim // 3) // 2))
        self.grid_size = grid_size
        self.is_causal = is_causal

    def _get_frame_pos(self, ids, H_patches=None, W_patches=None):
        if H_patches is None or W_patches is None:
            tokens_per_frame = int(self.grid_size * self.grid_size)
        else:
            tokens_per_frame = int(H_patches * W_patches)
        return ids // tokens_per_frame

    def _get_height_pos(self, ids, H_patches=None, W_patches=None):
        if H_patches is None or W_patches is None:
            tokens_per_frame = int(self.grid_size * self.grid_size)
            tokens_per_row = self.grid_size
        else:
            tokens_per_frame = int(H_patches * W_patches)
            tokens_per_row = W_patches
        frame_ids = self._get_frame_pos(ids, H_patches, W_patches)
        ids = ids - tokens_per_frame * frame_ids
        return ids // tokens_per_row

    def separate_positions(self, ids, H_patches=None, W_patches=None):
        if H_patches is None or W_patches is None:
            tokens_per_frame = int(self.grid_size * self.grid_size)
            tokens_per_row = self.grid_size
        else:
            tokens_per_frame = int(H_patches * W_patches)
            tokens_per_row = W_patches
        frame_ids = self._get_frame_pos(ids, H_patches, W_patches)
        height_ids = self._get_height_pos(ids, H_patches, W_patches)
        width_ids = (ids - tokens_per_frame * frame_ids) - tokens_per_row * height_ids
        return frame_ids, height_ids, width_ids

    def __call__(self, x, mask=None, attn_mask=None, T=None, H_patches=None, W_patches=None):
        B, N, C = x.shape
        
        # Compute QKV
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).transpose(0, 2, 3, 1, 4)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # [B, num_heads, N, D]

        # Get position embeddings
        if mask is not None:
            mask_expanded = mx.expand_dims(mask, 1)
            mask_expanded = mx.repeat(mask_expanded, self.num_heads, axis=1)
            d_mask, h_mask, w_mask = self.separate_positions(mask_expanded, H_patches, W_patches)
        else:
            # Create position indices for all N tokens
            mask_ids = mx.arange(N)
            d_mask, h_mask, w_mask = self.separate_positions(mask_ids, H_patches, W_patches)

        # Apply RoPE rotations
        s = 0
        qd = rotate_queries_or_keys(q[..., s : s + self.d_dim], pos=d_mask)
        kd = rotate_queries_or_keys(k[..., s : s + self.d_dim], pos=d_mask)
        s += self.d_dim
        
        qh = rotate_queries_or_keys(q[..., s : s + self.h_dim], pos=h_mask)
        kh = rotate_queries_or_keys(k[..., s : s + self.h_dim], pos=h_mask)
        s += self.h_dim
        
        qw = rotate_queries_or_keys(q[..., s : s + self.w_dim], pos=w_mask)
        kw = rotate_queries_or_keys(k[..., s : s + self.w_dim], pos=w_mask)
        s += self.w_dim

        # Combine rotated dimensions
        if s < self.head_dim:
            qr = q[..., s:]
            kr = k[..., s:]
            q = mx.concatenate([qd, qh, qw, qr], axis=-1)
            k = mx.concatenate([kd, kh, kw, kr], axis=-1)
        else:
            q = mx.concatenate([qd, qh, qw], axis=-1)
            k = mx.concatenate([kd, kh, kw], axis=-1)

        # Compute attention
        attn = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        attn = mx.softmax(attn, axis=-1)
        
        if self.attn_drop > 0 and self.training:
            mask = mx.random.bernoulli(1 - self.attn_drop, attn.shape)
            attn = attn * mask / (1 - self.attn_drop)
        
        x = attn @ v  # (B, num_heads, N, head_dim)
        x = x.transpose(0, 2, 1, 3)  # (B, N, num_heads, head_dim)
        x = x.reshape(B, N, self.num_heads * self.head_dim)  # (B, N, C)
        x = self.proj(x)
        
        if self.proj_drop_prob > 0 and self.training:
            mask = mx.random.bernoulli(1 - self.proj_drop_prob, x.shape)
            x = x * mask / (1 - self.proj_drop_prob)
        
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        is_causal=False,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop_prob = proj_drop
        self.is_causal = is_causal

    def __call__(self, x, mask=None, attn_mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).transpose(0, 2, 3, 1, 4)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        attn = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        
        if attn_mask is not None:
            attn = attn + attn_mask
        
        if self.is_causal:
            # Create causal mask
            causal_mask = mx.tril(mx.ones((N, N)), k=0)
            causal_mask = mx.where(causal_mask == 0, -1e9, 0.0)
            attn = attn + causal_mask
        
        attn = mx.softmax(attn, axis=-1)
        
        if self.attn_drop > 0 and self.training:
            mask = mx.random.bernoulli(1 - self.attn_drop, attn.shape)
            attn = attn * mask / (1 - self.attn_drop)

        x = attn @ v
        x = x.transpose(0, 2, 1, 3).reshape(B, N, C)
        x = self.proj(x)
        
        if self.proj_drop_prob > 0 and self.training:
            mask = mx.random.bernoulli(1 - self.proj_drop_prob, x.shape)
            x = x * mask / (1 - self.proj_drop_prob)
        
        return x


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        use_silu=False,
        wide_silu=True,
        grid_size=16,
        use_rope=False,
        grid_depth=1,
        **kwargs,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)  # Match PyTorch eps
        
        if use_rope:
            self.attn = RoPEAttention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                grid_size=grid_size,
                proj_drop=drop,
            )
        else:
            self.attn = Attention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                proj_drop=drop,
            )

        self.drop_path_prob = drop_path
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)  # Match PyTorch eps
        mlp_hidden_dim = int(dim * mlp_ratio)
        
        if use_silu:
            self.mlp = SwiGLUFFN(
                in_features=dim, 
                hidden_features=mlp_hidden_dim, 
                use_silu=use_silu, 
                wide_silu=wide_silu, 
                drop=drop
            )
        else:
            self.mlp = MLP(
                in_features=dim, 
                hidden_features=mlp_hidden_dim, 
                use_silu=use_silu, 
                drop=drop
            )

    def __call__(self, x, mask=None, attn_mask=None, T=None, H_patches=None, W_patches=None):
        # Apply drop path (stochastic depth)
        def drop_path(x, drop_prob):
            if drop_prob == 0.0 or not self.training:
                return x
            keep_prob = 1 - drop_prob
            # Create binary mask
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            random_tensor = mx.random.bernoulli(keep_prob, shape)
            return x * random_tensor / keep_prob
        
        y = self.norm1(x)
        if isinstance(self.attn, RoPEAttention):
            y = self.attn(y, mask=mask, attn_mask=attn_mask, T=T, H_patches=H_patches, W_patches=W_patches)
        else:
            y = self.attn(y, mask=mask, attn_mask=attn_mask)
        x = x + drop_path(y, self.drop_path_prob)
        
        y = self.norm2(x)
        x = x + drop_path(self.mlp(y), self.drop_path_prob)
        
        return x


class CrossAttention(nn.Module):
    """Cross Attention mechanism for MLX"""
    
    def __init__(self, dim, num_heads=12, qkv_bias=False, use_sdpa=True):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        # Note: PyTorch implementation doesn't have self.proj
        self.use_sdpa = use_sdpa

    def __call__(self, q, x):
        """
        q: query tokens (B, N_q, C)
        x: key/value tokens (B, N_kv, C)
        """
        B, N_q, C = q.shape
        N_kv = x.shape[1]
        
        # Compute query
        q_proj = self.q(q)  # (B, N_q, C)
        q_proj = q_proj.reshape(B, N_q, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)  # (B, num_heads, N_q, head_dim)
        
        # Compute key and value
        kv = self.kv(x)  # (B, N_kv, 2*C)
        kv = kv.reshape(B, N_kv, 2, self.num_heads, self.head_dim).transpose(2, 0, 3, 1, 4)  # (2, B, num_heads, N_kv, head_dim)
        k, v = kv[0], kv[1]  # Each is (B, num_heads, N_kv, head_dim)
        
        # Attention
        attn = (q_proj @ k.transpose(0, 1, 3, 2)) * self.scale  # (B, num_heads, N_q, N_kv)
        attn = mx.softmax(attn, axis=-1)
        
        # Apply attention to values
        out = attn @ v  # (B, num_heads, N_q, head_dim)
        out = out.transpose(0, 2, 1, 3).reshape(B, N_q, C)  # (B, N_q, C)
        
        return out


class CrossAttentionBlock(nn.Module):
    """Cross Attention Block with MLP for MLX"""
    
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False, use_silu=False, norm_layer=None):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.LayerNorm
        self.norm1 = norm_layer(dim)
        self.xattn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, use_silu=use_silu)

    def __call__(self, q, x):
        """
        q: query tokens (B, N_q, C)
        x: key/value tokens (B, N_kv, C)
        """
        # Cross attention (note: norm1 is applied to x, not q)
        y = self.xattn(q, self.norm1(x))
        q = q + y
        
        # MLP
        q = q + self.mlp(self.norm2(q))
        
        return q


class ACBlock(nn.Module):
    """Action-Conditioned Block for MLX - similar to Block but with action_tokens parameter"""
    
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        use_silu=False,
        wide_silu=True,
        grid_size=16,
        use_rope=False,
        grid_depth=1,
        **kwargs,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        
        if use_rope:
            self.attn = RoPEAttention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                grid_size=grid_size,
                proj_drop=drop,
            )
        else:
            self.attn = Attention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                proj_drop=drop,
            )

        self.drop_path_prob = drop_path
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        mlp_hidden_dim = int(dim * mlp_ratio)
        
        if use_silu:
            self.mlp = SwiGLUFFN(
                in_features=dim, 
                hidden_features=mlp_hidden_dim, 
                use_silu=use_silu, 
                wide_silu=wide_silu, 
                drop=drop
            )
        else:
            self.mlp = MLP(
                in_features=dim, 
                hidden_features=mlp_hidden_dim, 
                use_silu=use_silu, 
                drop=drop
            )

    def __call__(self, x, mask=None, attn_mask=None, T=None, H=None, W=None, action_tokens=0):
        """
        Forward pass for action-conditioned block.
        
        Args:
            x: input tokens (B, N, D) where N = T * (action_tokens + H*W)
            mask: optional mask
            attn_mask: optional attention mask
            T: number of time steps
            H: height of spatial grid
            W: width of spatial grid
            action_tokens: number of action/state tokens per time step
        """
        # Apply drop path (stochastic depth)
        def drop_path(x, drop_prob):
            if drop_prob == 0.0 or not self.training:
                return x
            keep_prob = 1 - drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            random_tensor = mx.random.bernoulli(keep_prob, shape)
            return x * random_tensor / keep_prob
        
        y = self.norm1(x)
        if isinstance(self.attn, RoPEAttention):
            # Pass spatial dimensions as H_patches and W_patches
            y = self.attn(y, mask=mask, attn_mask=attn_mask, T=T, H_patches=H, W_patches=W)
        else:
            y = self.attn(y, mask=mask, attn_mask=attn_mask)
        x = x + drop_path(y, self.drop_path_prob)
        
        y = self.norm2(x)
        x = x + drop_path(self.mlp(y), self.drop_path_prob)
        
        return x
