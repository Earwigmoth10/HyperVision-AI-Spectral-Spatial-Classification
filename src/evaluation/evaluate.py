"""Re-evaluate a checkpoint on the test pixels of its own saved split."""
from __future__ import annotations

import numpy as np

from ..data.splits import TEST
from ..inference.predict import classify_cube
from .metrics import compute_metrics


def evaluate_checkpoint(model, ckpt: dict, data, device="cpu") -> dict:
    if data.name != ckpt["dataset"]:
        raise ValueError(f"Checkpoint is for {ckpt['dataset']}, not {data.name}")
    split = ckpt["split"].numpy()
    coords = np.argwhere(split == TEST)
    pred, _ = classify_cube(model, ckpt, data.cube, device, coords)
    r, c = coords[:, 0], coords[:, 1]
    return compute_metrics(data.gt[r, c] - 1, pred[r, c] - 1, ckpt["n_classes"])
