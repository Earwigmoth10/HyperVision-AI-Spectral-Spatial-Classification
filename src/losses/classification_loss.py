"""Cross-entropy variants. CE = -log p(true class), averaged over the batch."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def class_weights(train_labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Square-root inverse frequency from TRAINING labels, mean 1 over present classes."""
    counts = np.bincount(train_labels, minlength=n_classes).astype(float)
    w = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
    w /= w[counts > 0].mean()
    return torch.tensor(w, dtype=torch.float32)


def build_loss(name: str, train_labels: np.ndarray, n_classes: int,
               smoothing: float = 0.1) -> nn.Module:
    if name == "cross_entropy":
        return nn.CrossEntropyLoss()
    if name == "weighted":
        return nn.CrossEntropyLoss(weight=class_weights(train_labels, n_classes))
    if name == "label_smoothing":
        return nn.CrossEntropyLoss(label_smoothing=smoothing)
    raise ValueError(f"Unknown loss '{name}'")
