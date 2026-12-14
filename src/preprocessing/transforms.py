"""Augmentations that leave each pixel's spectrum unchanged."""
from __future__ import annotations

import torch


def random_flip_rotate(spectral_patch: torch.Tensor, spatial_patch: torch.Tensor):
    """Apply the same flip/rotation to both (channels, P, P) tensors.

    A nadir-view land scene has no preferred orientation. The centre pixel stays fixed.
    """
    k = int(torch.randint(0, 4, (1,)))
    flip = bool(torch.randint(0, 2, (1,)))
    out = []
    for t in (spectral_patch, spatial_patch):
        t = torch.rot90(t, k, dims=(-2, -1))
        out.append(torch.flip(t, dims=(-1,)) if flip else t)
    return out[0], out[1]
