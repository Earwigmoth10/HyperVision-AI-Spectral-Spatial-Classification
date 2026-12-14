"""Shared validation-based hyperparameter search for classical models."""
from __future__ import annotations

import numpy as np

from ..evaluation.metrics import compute_metrics


def select_on_validation(candidates, x_train, y_train, x_val, y_val, n_classes: int):
    """Fit each (params, estimator) on train; keep the best validation macro-F1."""
    if len(np.unique(y_train)) < 2:
        raise ValueError("Need at least two classes in the training set")
    best = None
    for params, model in candidates:
        model.fit(x_train, y_train)
        score = compute_metrics(y_val, model.predict(x_val), n_classes)["macro_f1"]
        if best is None or score > best[0]:
            best = (score, params, model)
    return best[2], {"params": best[1], "val_macro_f1": best[0]}
