"""k-nearest neighbours on standardised spectra."""
from __future__ import annotations

from sklearn.neighbors import KNeighborsClassifier

from .common import select_on_validation


def fit(x_train, y_train, x_val, y_val, n_classes: int, seed: int = 0):
    grid = [({"k": k}, KNeighborsClassifier(k, weights="distance"))
            for k in (1, 3, 5, 9) if k <= len(x_train)]
    return select_on_validation(grid, x_train, y_train, x_val, y_val, n_classes)
