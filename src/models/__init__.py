"""src/models package."""

from .spatial_model import SpatialModel
from .spectral_model import SpectralModel
from .spectral_spatial_model import SpectralSpatialModel

MODEL_NAMES = ("spectral", "spatial", "fusion", "attention")


def build_model(name: str, n_classes: int, spatial_channels: int, cfg: dict):
    """Create a model from its name and the 'model' section of a config."""
    fd, drop = cfg.get("feature_dim", 64), cfg.get("dropout", 0.3)
    if name == "spectral":
        return SpectralModel(n_classes, fd, drop)
    if name == "spatial":
        return SpatialModel(n_classes, spatial_channels, fd, drop)
    if name in ("fusion", "attention", "attention_spectral", "attention_spatial"):
        return SpectralSpatialModel(
            n_classes, spatial_channels, fd, drop, cfg.get("fusion", "concat"),
            spectral_attention=name in ("attention", "attention_spectral"),
            spatial_attention=name in ("attention", "attention_spatial"))
    raise KeyError(f"Unknown model '{name}'")
