"""Fixtures. ALL data here is SYNTHETIC and only checks that code behaves correctly."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def synthetic_scene(h=40, w=40, bands=24, n_classes=4, seed=0):
    """Square tiles of different classes, each with its own noisy artificial spectrum."""
    rng = np.random.default_rng(seed)
    gt = ((np.arange(h)[:, None] // 5 + np.arange(w)[None, :] // 5) % n_classes) + 1
    x = np.linspace(0, 3, bands)
    signatures = np.stack([100 + 30 * np.sin(x * (c + 1)) for c in range(n_classes)])
    cube = signatures[gt - 1] + rng.normal(0, 3, (h, w, bands))
    return cube.astype(np.float32), gt.astype(np.int64)


@pytest.fixture
def scene():
    return synthetic_scene()
