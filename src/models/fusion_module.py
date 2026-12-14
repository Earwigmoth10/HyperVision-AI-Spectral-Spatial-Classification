"""Fusion of equal-sized spectral and spatial feature vectors."""
from __future__ import annotations

import torch
from torch import nn


class FusionModule(nn.Module):
    """'concat': [spectral, spatial] (2D) -> D. 'gated': g*spectral + (1-g)*spatial.

    Each vector is layer-normalised first so neither branch dominates only because of scale.
    """

    def __init__(self, feature_dim: int = 64, mode: str = "concat", dropout: float = 0.3):
        super().__init__()
        if mode not in ("concat", "gated"):
            raise ValueError("fusion mode must be 'concat' or 'gated'")
        self.mode = mode
        self.norm_a, self.norm_b = nn.LayerNorm(feature_dim), nn.LayerNorm(feature_dim)
        out = 2 * feature_dim if mode == "concat" else feature_dim
        self.gate = nn.Linear(2 * feature_dim, feature_dim) if mode == "gated" else None
        self.mix = nn.Sequential(nn.Linear(out, feature_dim), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, spectral: torch.Tensor, spatial: torch.Tensor) -> torch.Tensor:
        a, b = self.norm_a(spectral), self.norm_b(spatial)
        joined = torch.cat([a, b], 1)
        if self.gate is not None:
            g = torch.sigmoid(self.gate(joined))
            joined = g * a + (1 - g) * b
        return self.mix(joined)
