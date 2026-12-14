"""2-D CNN over a small neighbourhood of band-derived images."""
from __future__ import annotations

import torch
from torch import nn

from .attention_modules import SpatialAttention


class SpatialEncoder(nn.Module):
    """(B, channels, P, P) -> (B, feature_dim).

    Channels are principal-component images, not the full spectrum. Pooling to 3x3 keeps a
    coarse layout of the neighbourhood around the centre pixel.
    """

    def __init__(self, in_channels: int = 1, feature_dim: int = 64, use_attention: bool = False):
        super().__init__()

        def block(i: int, o: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())

        self.conv = nn.Sequential(block(in_channels, 32), block(32, 64), block(64, 64))
        self.attention = SpatialAttention() if use_attention else nn.Identity()
        self.pool = nn.AdaptiveAvgPool2d(3)
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(64 * 9, feature_dim), nn.ReLU())

    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        if patch.ndim != 4:
            raise ValueError("Expected (batch, channels, height, width)")
        return self.proj(self.pool(self.attention(self.conv(patch))))
