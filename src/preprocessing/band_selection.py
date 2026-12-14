"""Band removal and PCA (fitted on training pixels only)."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


def remove_bands(cube: np.ndarray, indices: list[int],
                 wavelengths: np.ndarray | None = None):
    """Drop listed zero-based bands and keep the wavelength vector aligned."""
    n = cube.shape[-1]
    if any(i < 0 or i >= n for i in indices):
        raise IndexError(f"Band index outside 0..{n - 1}")
    keep = np.setdiff1d(np.arange(n), indices)
    wl = None if wavelengths is None else np.asarray(wavelengths)[keep]
    return cube[..., keep], wl, keep


class PCAReducer:
    """Project spectra onto principal components learned from training pixels."""

    def __init__(self, n_components: int):
        self.n_components = n_components
        self.mean = self.components = None
        self.explained_variance_ratio = None

    def fit(self, spectra: np.ndarray) -> "PCAReducer":
        if self.n_components > min(spectra.shape):
            raise ValueError("n_components exceeds number of samples or bands")
        pca = PCA(self.n_components, svd_solver="full").fit(spectra.astype(np.float64))
        self.mean = pca.mean_.astype(np.float32)
        self.components = pca.components_.astype(np.float32)
        self.explained_variance_ratio = pca.explained_variance_ratio_.tolist()
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        if self.components is None:
            raise RuntimeError("Call fit() before transform()")
        shape = data.shape[:-1]
        flat = data.reshape(-1, data.shape[-1]) - self.mean
        return (flat @ self.components.T).astype(np.float32).reshape(*shape, self.n_components)

    def state_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "components": self.components.tolist()}

    @classmethod
    def from_state(cls, state: dict) -> "PCAReducer":
        obj = cls(len(state["components"]))
        obj.mean = np.array(state["mean"], np.float32)
        obj.components = np.array(state["components"], np.float32)
        return obj
