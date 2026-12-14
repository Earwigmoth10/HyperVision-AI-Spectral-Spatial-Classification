"""Spectral (band-position) and spatial (pixel-position) attention."""
from __future__ import annotations

import torch
from torch import nn


class SpectralAttention(nn.Module):
    """Weights positions along the wavelength axis of a 1-D feature map.

    Average and max pooling over channels describe each position; a small convolution turns
    them into a weight in (0, 1). The last weights are kept in `last_weights` for plotting.
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv1d(2, 1, kernel_size, padding=kernel_size // 2)
        self.last_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, L)
        pooled = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        w = torch.sigmoid(self.conv(pooled))
        self.last_weights = w.detach()
        return x * w


class SpatialAttention(nn.Module):
    """CBAM-style spatial attention (Woo et al., 2018) over a 2-D feature map."""

    def __init__(self, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2)
        self.last_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, H, W)
        pooled = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        w = torch.sigmoid(self.conv(pooled))
        self.last_weights = w.detach()
        return x * w
