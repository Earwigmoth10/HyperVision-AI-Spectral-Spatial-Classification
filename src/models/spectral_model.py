"""Spectral-only classifier: sees one pixel's spectrum, no neighbours."""
from __future__ import annotations

import torch
from torch import nn

from .spectral_encoder import SpectralEncoder


def centre_spectrum(spectral_patch: torch.Tensor) -> torch.Tensor:
    """(B, bands, P, P) -> (B, bands) at the patch centre."""
    r, c = spectral_patch.shape[-2] // 2, spectral_patch.shape[-1] // 2
    return spectral_patch[:, :, r, c]


class SpectralModel(nn.Module):
    def __init__(self, n_classes: int, feature_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.encoder = SpectralEncoder(feature_dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feature_dim, n_classes))

    def forward(self, spectral_patch: torch.Tensor, spatial_patch: torch.Tensor | None = None):
        return self.head(self.encoder(centre_spectrum(spectral_patch)))
