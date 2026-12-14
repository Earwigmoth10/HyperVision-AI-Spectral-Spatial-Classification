"""Apply a saved checkpoint to a cube using the training-time preprocessing."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..models import build_model
from ..preprocessing.band_selection import PCAReducer
from ..preprocessing.normalization import BandStandardizer
from ..preprocessing.patch_extraction import PatchDataset
from ..training.trainer import predict_proba


def load_checkpoint(path: str | Path, device="cpu"):
    """Return (model, checkpoint dict). Only tensors and plain types are unpickled."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint at {path}; train a model first")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["model_name"], ckpt["n_classes"], len(ckpt["pca"]["components"]),
                        ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def classify_cube(model, ckpt: dict, cube: np.ndarray, device="cpu", coords=None,
                  batch_size: int = 256):
    """Return (class map with values 1..n, max-probability map). Unrequested pixels are 0."""
    cube = BandStandardizer.from_state(ckpt["normalizer"]).transform(cube)
    spatial = PCAReducer.from_state(ckpt["pca"]).transform(cube)
    if coords is None:
        coords = np.argwhere(np.ones(cube.shape[:2], bool))
    dataset = PatchDataset(cube, spatial, coords, np.zeros(len(coords), int), ckpt["patch_size"])
    proba = predict_proba(model, dataset, device, batch_size)
    classes = np.zeros(cube.shape[:2], np.int64)
    confidence = np.zeros(cube.shape[:2], np.float32)
    classes[coords[:, 0], coords[:, 1]] = proba.argmax(1) + 1
    confidence[coords[:, 0], coords[:, 1]] = proba.max(1)
    return classes, confidence
