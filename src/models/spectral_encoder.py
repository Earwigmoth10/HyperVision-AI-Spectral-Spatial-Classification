"""1-D CNN over the spectrum of the centre pixel."""
from __future__ import annotations

import torch
from torch import nn

from .attention_modules import SpectralAttention


class SpectralEncoder(nn.Module):
    """(B, bands) -> (B, feature_dim).

    Convolutions learn local shapes (slopes, absorption dips) along wavelength. Pooling keeps
    8 bins so the network still knows roughly *where* in the spectrum a shape occurred.
    """

    def __init__(self, feature_dim: int = 64, use_attention: bool = False):
        super().__init__()

        def block(i: int, o: int, k: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o),
                                 nn.ReLU(), nn.MaxPool1d(2))

        self.conv = nn.Sequential(block(1, 16, 7), block(16, 32, 5), block(32, 64, 3))
        self.attention = SpectralAttention() if use_attention else nn.Identity()
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8, feature_dim), nn.ReLU())

    def forward(self, spectrum: torch.Tensor) -> torch.Tensor:
        if spectrum.ndim != 2 or spectrum.shape[1] < 8:
            raise ValueError("Expected (batch, bands) with at least 8 bands")
        x = self.conv(spectrum.unsqueeze(1))
        return self.proj(self.pool(self.attention(x)))
