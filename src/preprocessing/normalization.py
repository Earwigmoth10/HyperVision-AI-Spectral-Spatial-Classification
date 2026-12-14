"""Per-band standardisation fitted on training spectra only."""
from __future__ import annotations

import numpy as np


class BandStandardizer:
    """z = (x - mean_band) / std_band, with statistics from the training pixels."""

    def __init__(self, mean: np.ndarray | None = None, std: np.ndarray | None = None):
        self.mean, self.std = mean, std

    def fit(self, spectra: np.ndarray) -> "BandStandardizer":
        if spectra.ndim != 2 or len(spectra) < 2:
            raise ValueError("fit expects at least two spectra shaped (pixels, bands)")
        if not np.isfinite(spectra).all():
            raise ValueError("Training spectra contain NaN or Inf; clean the cube first")
        spectra = spectra.astype(np.float64)
        self.mean = spectra.mean(0).astype(np.float32)
        std = spectra.std(0)
        self.std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        if self.mean is None:
            raise RuntimeError("Call fit() before transform()")
        if data.shape[-1] != len(self.mean):
            raise ValueError(f"Expected {len(self.mean)} bands, got {data.shape[-1]}")
        return ((data - self.mean) / self.std).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, state: dict) -> "BandStandardizer":
        return cls(np.array(state["mean"], np.float32), np.array(state["std"], np.float32))
