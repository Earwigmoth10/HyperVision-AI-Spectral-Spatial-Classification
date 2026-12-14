"""Loading and validation of hyperspectral cubes (Height x Width x Bands)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.io import loadmat


@dataclass(frozen=True)
class DatasetSpec:
    """Published properties used to verify downloaded files."""

    name: str
    cube_file: str
    cube_key: str
    gt_file: str
    gt_key: str
    shape: tuple[int, int, int]
    class_names: tuple[str, ...]
    class_counts: tuple[int, ...]
    sensor: str
    pixel_size_m: float | None = None
    false_color_bands: tuple[int, int, int] = (50, 27, 17)


@dataclass
class HSIData:
    """A loaded scene. Label 0 means 'unlabelled'; classes are 1..n."""

    name: str
    cube: np.ndarray
    gt: np.ndarray
    class_names: tuple[str, ...]
    wavelengths: np.ndarray | None = None
    verified: bool = False
    info: dict = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def n_bands(self) -> int:
        return self.cube.shape[-1]


def load_array(path: str | Path, key: str | None = None) -> np.ndarray:
    """Load an array from .mat (classic or v7.3), .npy or ENVI (.hdr)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md for download steps.")
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if suffix == ".hdr":
        try:
            import spectral.io.envi as envi
        except ImportError as exc:
            raise ImportError("ENVI files need the 'spectral' package.") from exc
        return np.asarray(envi.open(str(path)).load())
    if suffix != ".mat":
        raise ValueError(f"Unsupported file type: {suffix}")
    try:
        content = loadmat(path)
    except NotImplementedError:  # MATLAB v7.3 files are HDF5
        import h5py

        with h5py.File(path, "r") as f:
            content = {k: np.array(f[k]).T for k in f.keys()}
    keys = [k for k in content if not k.startswith("__")]
    if key in content:
        return content[key]
    if len(keys) == 1:
        return content[keys[0]]
    raise KeyError(f"Key '{key}' not in {path.name}; available: {keys}")


def validate(cube: np.ndarray, gt: np.ndarray, n_classes: int) -> dict:
    """Check dimensions, types and labels; count invalid values. Raises on fatal errors."""
    if cube.ndim != 3:
        raise ValueError(f"Cube must be Height x Width x Bands, got shape {cube.shape}")
    if gt.ndim != 2 or gt.shape != cube.shape[:2]:
        raise ValueError(f"Label map {gt.shape} does not match cube {cube.shape[:2]}")
    if not np.issubdtype(cube.dtype, np.number) or np.iscomplexobj(cube):
        raise TypeError(f"Cube must be real numeric, got {cube.dtype}")
    if not np.all(np.equal(np.mod(gt, 1), 0)):
        raise ValueError("Labels must be integers")
    if gt.min() < 0 or gt.max() > n_classes:
        raise ValueError(f"Labels must lie in 0..{n_classes}, got {gt.min()}..{gt.max()}")
    finite = np.isfinite(cube)
    flat = cube.reshape(-1, cube.shape[-1])
    return {
        "dtype": str(cube.dtype),
        "non_finite_values": int((~finite).sum()),
        "negative_values": int((cube[finite] < 0).sum()),
        "constant_bands": int(sum(np.ptp(flat[:, b]) == 0 for b in range(flat.shape[1]))),
        "labelled_pixels": int((gt > 0).sum()),
    }


def clean_invalid(cube: np.ndarray) -> np.ndarray:
    """Replace NaN/Inf by the median of the finite values of the same band.

    This is a per-scene, label-free repair; the published scenes are not expected to need it.
    """
    out = cube.astype(np.float32, copy=True)
    for b in range(out.shape[-1]):
        band = out[..., b]
        bad = ~np.isfinite(band)
        if bad.any():
            if bad.all():
                raise ValueError(f"Band {b} contains no finite values")
            band[bad] = np.median(band[~bad])
    return out


def class_distribution(gt: np.ndarray, n_classes: int) -> np.ndarray:
    """Number of labelled pixels per class 1..n."""
    return np.bincount(gt.ravel().astype(int), minlength=n_classes + 1)[1:]


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_scene(spec: DatasetSpec, root: str | Path, strict: bool = True) -> HSIData:
    """Load a scene and compare it with its published shape and class counts."""
    root = Path(root)
    cube = load_array(root / spec.cube_file, spec.cube_key)
    gt = np.asarray(load_array(root / spec.gt_file, spec.gt_key))
    info = validate(cube, gt, len(spec.class_names))
    counts = class_distribution(gt, len(spec.class_names))
    problems = []
    if cube.shape != spec.shape:
        problems.append(f"shape {cube.shape} != published {spec.shape}")
    if tuple(counts.tolist()) != spec.class_counts:
        problems.append(f"class counts differ: {counts.tolist()}")
    if problems and strict:
        raise ValueError(f"{spec.name} failed verification: " + "; ".join(problems))
    info.update(
        sensor=spec.sensor,
        problems=problems,
        cube_sha256=sha256(root / spec.cube_file),
        gt_sha256=sha256(root / spec.gt_file),
    )
    return HSIData(spec.name, clean_invalid(cube), gt.astype(np.int64), spec.class_names,
                   None, not problems, info)
