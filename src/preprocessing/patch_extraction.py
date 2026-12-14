"""Lazy patch extraction: patches are cut on demand to save memory."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .transforms import random_flip_rotate


def pad_cube(cube: np.ndarray, patch_size: int) -> np.ndarray:
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError("patch_size must be a positive odd number")
    r = patch_size // 2
    return np.pad(cube, ((r, r), (r, r), (0, 0)), mode="reflect")


def extract_patch(padded: np.ndarray, row: int, col: int, patch_size: int) -> np.ndarray:
    """Patch centred on (row, col) of the ORIGINAL image, shaped (P, P, channels)."""
    return padded[row:row + patch_size, col:col + patch_size]


class PatchDataset(Dataset):
    """Yields (spectral patch, spatial patch, class index).

    spectral patch: all standardised bands (B, P, P); models that are spectral-only read
    just its centre pixel. spatial patch: a few principal components (C, P, P).
    """

    def __init__(self, cube: np.ndarray, spatial: np.ndarray, coords: np.ndarray,
                 labels: np.ndarray, patch_size: int, augment: bool = False):
        self.cube = pad_cube(cube, patch_size)
        self.spatial = pad_cube(spatial, patch_size)
        self.coords, self.labels = coords, labels
        self.patch_size, self.augment = patch_size, augment

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, i: int):
        r, c = self.coords[i]
        a, b = (torch.from_numpy(np.ascontiguousarray(
            extract_patch(x, r, c, self.patch_size).transpose(2, 0, 1)))
            for x in (self.cube, self.spatial))
        if self.augment:
            a, b = random_flip_rotate(a, b)
        return a, b, int(self.labels[i])
