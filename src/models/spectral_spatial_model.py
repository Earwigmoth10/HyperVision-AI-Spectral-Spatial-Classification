"""Dual-branch spectral-spatial network, optionally with attention."""
from __future__ import annotations

import torch
from torch import nn

from .fusion_module import FusionModule
from .spatial_encoder import SpatialEncoder
from .spectral_encoder import SpectralEncoder
from .spectral_model import centre_spectrum


class SpectralSpatialModel(nn.Module):
    """Spectral branch (centre spectrum) + spatial branch (PC patch) -> fusion -> classes."""

    def __init__(self, n_classes: int, spatial_channels: int = 1, feature_dim: int = 64,
                 dropout: float = 0.3, fusion: str = "concat",
                 spectral_attention: bool = False, spatial_attention: bool = False):
        super().__init__()
        self.spectral = SpectralEncoder(feature_dim, spectral_attention)
        self.spatial = SpatialEncoder(spatial_channels, feature_dim, spatial_attention)
        self.fusion = FusionModule(feature_dim, fusion, dropout)
        self.head = nn.Linear(feature_dim, n_classes)

    def forward(self, spectral_patch: torch.Tensor, spatial_patch: torch.Tensor):
        a = self.spectral(centre_spectrum(spectral_patch))
        b = self.spatial(spatial_patch)
        return self.head(self.fusion(a, b))
