"""Readable ~2-4M parameter PyTorch U-Net for Stage 1 from-scratch DDPM."""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from daedalus.ddpm.records import DdpmError


def _norm_groups(channels: int, max_groups: int = 8) -> int:
    """Pick the largest GroupNorm group count <= max_groups that evenly divides channels."""
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    """Standard Transformer/DDPM sinusoidal timestep embedding."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim < 2 or dim % 2 != 0:
            raise DdpmError(f"SinusoidalTimeEmbedding dim must be an even integer >= 2, got {dim}")
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        exponent = -math.log(10000.0) * torch.arange(
            half, device=timesteps.device, dtype=torch.float32
        ) / max(half - 1, 1)
        freqs = torch.exp(exponent)
        args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat((torch.sin(args), torch.cos(args)), dim=-1)


class ResBlock(nn.Module):
    """Residual convolutional block with GroupNorm, SiLU, and additive timestep conditioning."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_norm_groups(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels),
        )
        self.norm2 = nn.GroupNorm(_norm_groups(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(t_emb).unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(F.silu(self.norm2(h)))
        return cast(torch.Tensor, h + self.skip(x))


class SelfAttention2d(nn.Module):
    """Multi-head spatial self-attention applied at the U-Net bottleneck."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        heads = num_heads
        while heads > 1 and channels % heads != 0:
            heads -= 1
        self.num_heads = heads
        self.head_dim = channels // heads
        self.norm = nn.GroupNorm(_norm_groups(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(self.norm(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.view(b, self.num_heads, self.head_dim, n).transpose(2, 3)  # (B, H, N, D)
        k = k.view(b, self.num_heads, self.head_dim, n).transpose(2, 3)
        v = v.view(b, self.num_heads, self.head_dim, n).transpose(2, 3)

        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(2, 3).contiguous().view(b, c, h, w)
        return cast(torch.Tensor, x + self.proj(attn_out))


class Downsample2d(nn.Module):
    """Factor-of-2 spatial downsampling via strided 3x3 convolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.conv(x))


class Upsample2d(nn.Module):
    """Factor-of-2 spatial upsampling via nearest interpolation + 3x3 convolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return cast(torch.Tensor, self.conv(x))


class DdpmUNet(nn.Module):
    """Readable 3-level PyTorch U-Net with bottleneck self-attention (~3.2M params at base=64).

    Supports both 1-channel (Fashion-MNIST) and 3-channel (32x32 RGB Pixel Sprites) inputs.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        channel_mults: tuple[int, ...] = (1, 2, 2),
    ) -> None:
        super().__init__()
        if in_channels not in (1, 3):
            raise DdpmError(f"in_channels must be 1 or 3, got {in_channels}")
        if base_channels < 4 or base_channels % 2 != 0:
            raise DdpmError(f"base_channels must be an even integer >= 4, got {base_channels}")
        if len(channel_mults) < 2:
            raise DdpmError("channel_mults must define at least 2 resolution levels")

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.channel_mults = channel_mults

        time_dim = base_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.stem = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        # Encoder levels: 2 residual blocks per resolution level, saving 1 skip per level
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        skip_channels: list[int] = []
        curr_ch = base_channels

        for level_idx, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            block1 = ResBlock(curr_ch, out_ch, time_dim)
            block2 = ResBlock(out_ch, out_ch, time_dim)
            self.down_blocks.append(nn.ModuleList([block1, block2]))
            skip_channels.append(out_ch)
            curr_ch = out_ch
            if level_idx < len(channel_mults) - 1:
                self.downsamples.append(Downsample2d(curr_ch))

        # Bottleneck (with spatial self-attention)
        self.mid_block1 = ResBlock(curr_ch, curr_ch, time_dim)
        self.mid_attn = SelfAttention2d(curr_ch, num_heads=4)
        self.mid_block2 = ResBlock(curr_ch, curr_ch, time_dim)

        # Decoder levels: concatenate matching encoder skip and refine
        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for level_idx, mult in enumerate(reversed(channel_mults)):
            out_ch = base_channels * mult
            skip_ch = skip_channels.pop()
            self.up_blocks.append(ResBlock(curr_ch + skip_ch, out_ch, time_dim))
            curr_ch = out_ch
            if level_idx < len(channel_mults) - 1:
                self.upsamples.append(Upsample2d(curr_ch))

        self.out_norm = nn.GroupNorm(_norm_groups(curr_ch), curr_ch)
        self.out_conv = nn.Conv2d(curr_ch, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(timesteps)
        h = self.stem(x)
        skips: list[torch.Tensor] = []

        for level_idx, pair in enumerate(self.down_blocks):
            assert isinstance(pair, nn.ModuleList)
            for block in pair:
                h = block(h, t_emb)
            skips.append(h)
            if level_idx < len(self.downsamples):
                h = self.downsamples[level_idx](h)

        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        for level_idx, block in enumerate(self.up_blocks):
            skip = skips.pop()
            h = block(torch.cat((h, skip), dim=1), t_emb)
            if level_idx < len(self.upsamples):
                h = self.upsamples[level_idx](h)

        return cast(torch.Tensor, self.out_conv(F.silu(self.out_norm(h))))


def count_parameters(model: nn.Module) -> int:
    """Return the exact total number of trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
