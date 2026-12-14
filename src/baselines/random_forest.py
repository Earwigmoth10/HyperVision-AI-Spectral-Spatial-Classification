"""Random forest on standardised spectra."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

from .common import select_on_validation


def fit(x_train, y_train, x_val, y_val, n_classes: int, seed: int = 0):
    grid = [({"max_features": m, "min_samples_leaf": leaf},
             RandomForestClassifier(300, max_features=m, min_samples_leaf=leaf,
                                    random_state=seed, n_jobs=-1))
            for m in ("sqrt", 0.2) for leaf in (1, 3)]
    return select_on_validation(grid, x_train, y_train, x_val, y_val, n_classes)
