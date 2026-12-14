"""Spatial-only classifier.

Input: principal-component patch(es) (default: PC1 only). It does NOT see the spectral
shape of any pixel.
"""
from __future__ import annotations

import torch
from torch import nn

from .spatial_encoder import SpatialEncoder


class SpatialModel(nn.Module):
    def __init__(self, n_classes: int, spatial_channels: int = 1, feature_dim: int = 64,
                 dropout: float = 0.3):
        super().__init__()
        self.encoder = SpatialEncoder(spatial_channels, feature_dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feature_dim, n_classes))

    def forward(self, spectral_patch: torch.Tensor | None, spatial_patch: torch.Tensor):
        return self.head(self.encoder(spatial_patch))
