"""RBF-kernel SVM on standardised spectra."""
from __future__ import annotations

from sklearn.svm import SVC

from .common import select_on_validation


def fit(x_train, y_train, x_val, y_val, n_classes: int, seed: int = 0):
    grid = [({"C": c, "gamma": g}, SVC(C=c, gamma=g, kernel="rbf"))
            for c in (1, 10, 100, 1000) for g in ("scale", 0.001, 0.01)]
    return select_on_validation(grid, x_train, y_train, x_val, y_val, n_classes)
