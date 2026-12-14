"""Classification metrics computed from a confusion matrix (rows = truth)."""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same shape")
    for y in (y_true, y_pred):
        if y.min() < 0 or y.max() >= n_classes:
            raise ValueError("Class index out of range")
    return np.bincount(n_classes * y_true + y_pred,
                       minlength=n_classes ** 2).reshape(n_classes, n_classes)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict:
    """OA, AA, kappa, per-class accuracy/precision/recall/F1.

    AA and macro scores average over classes that occur in y_true; absent classes are null.
    """
    cm = confusion_matrix(y_true, y_pred, n_classes)
    total = cm.sum()
    support, predicted, hit = cm.sum(1), cm.sum(0), np.diag(cm)
    present = support > 0
    recall = hit / np.maximum(support, 1)
    precision = hit / np.maximum(predicted, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    oa = hit.sum() / total
    expected = (support * predicted).sum() / total ** 2
    kappa = (oa - expected) / (1 - expected) if expected < 1 else 0.0

    def per_class(v):
        return [float(x) if p else None for x, p in zip(v, present)]

    return {
        "overall_accuracy": float(oa),
        "average_accuracy": float(recall[present].mean()),
        "kappa": float(kappa),
        "macro_precision": float(precision[present].mean()),
        "macro_recall": float(recall[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "per_class_accuracy": per_class(recall),
        "per_class_precision": per_class(precision),
        "per_class_recall": per_class(recall),
        "per_class_f1": per_class(f1),
        "support": support.tolist(),
        "confusion_matrix": cm.tolist(),
    }
