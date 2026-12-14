"""One code path shared by every experiment, so comparisons use identical data."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from .baselines import knn, random_forest, svm
from .data import DATASETS, load_dataset
from .data.splits import TEST, TRAIN, VAL, leakage_report, make_split, split_counts
from .evaluation.metrics import compute_metrics
from .losses.classification_loss import build_loss
from .models import build_model
from .preprocessing.band_selection import PCAReducer
from .preprocessing.normalization import BandStandardizer
from .preprocessing.patch_extraction import PatchDataset, pad_cube
from .training.trainer import predict_proba, train_model
from .utils.logging import get_logger
from .utils.reproducibility import resolve_device, set_seed
from .utils.visualization import plot_history

BASELINES = {"svm": svm, "random_forest": random_forest, "knn": knn}
CONFIG_FOR_MODEL = {"spectral": "spectral_config.yaml", "spatial": "spatial_config.yaml",
                    "fusion": "fusion_config.yaml", "attention": "fusion_config.yaml",
                    "attention_spectral": "fusion_config.yaml",
                    "attention_spatial": "fusion_config.yaml"}
ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@dataclass
class Prepared:
    """Data after splitting and train-only preprocessing."""

    data: object
    split: np.ndarray
    cube: np.ndarray            # standardised (H, W, B)
    spatial: np.ndarray         # components (H, W, C)
    normalizer: BandStandardizer
    pca: PCAReducer
    patch_size: int
    protocol: str
    seed: int

    def coords_labels(self, part: int):
        coords = np.argwhere(self.split == part)
        return coords, self.data.gt[coords[:, 0], coords[:, 1]] - 1

    def dataset(self, part: int, augment: bool = False) -> PatchDataset:
        coords, labels = self.coords_labels(part)
        return PatchDataset(self.cube, self.spatial, coords, labels, self.patch_size, augment)

    def spectra(self, part: int, neighbourhood_mean: bool = False):
        """Pixel spectra for classical models, optionally with the patch-mean spectrum."""
        coords, labels = self.coords_labels(part)
        x = self.cube[coords[:, 0], coords[:, 1]]
        if neighbourhood_mean:
            p = self.patch_size
            padded = pad_cube(self.cube, p)
            mean = np.stack([padded[r:r + p, c:c + p].mean((0, 1)) for r, c in coords])
            x = np.concatenate([x, mean], 1)
        return x, labels


def prepare(cfg: dict, protocol: str, seed: int, train_fraction: float | None = None,
            spatial_components: int = 1, data=None) -> Prepared:
    data = data or load_dataset(cfg["dataset"], ROOT / cfg["data_root"],
                                cfg["strict_verification"])
    split = make_split(protocol, data.gt, cfg["patch_size"], cfg["split"], seed, train_fraction)
    train_spectra = data.cube[split == TRAIN]
    normalizer = BandStandardizer().fit(train_spectra)
    cube = normalizer.transform(data.cube)
    pca = PCAReducer(spatial_components).fit(cube[split == TRAIN])
    return Prepared(data, split, cube, pca.transform(cube), normalizer, pca,
                    cfg["patch_size"], protocol, seed)


def _summarise(prep: Prepared, model_name: str, y_true, y_pred, extra: dict) -> dict:
    n = prep.data.n_classes
    counts = split_counts(prep.data.gt, prep.split, n)
    return {
        "model": model_name, "dataset": prep.data.name, "protocol": prep.protocol,
        "seed": prep.seed, "patch_size": prep.patch_size,
        "data_verified": prep.data.verified,
        "class_names": list(prep.data.class_names), "split_counts": counts,
        "classes_missing_from_training": [
            prep.data.class_names[i] for i in range(n) if counts["train"][i] == 0],
        "leakage": leakage_report(prep.split, prep.patch_size),
        "test": compute_metrics(y_true, y_pred, n), **extra,
    }


def _save(result: dict, out: Path, tag: str) -> None:
    (out / "metrics" / "runs").mkdir(parents=True, exist_ok=True)
    with open(out / "metrics" / "runs" / f"{tag}.json", "w") as f:
        json.dump(result, f, indent=1)


def run_baseline(prep: Prepared, name: str, out: Path, tag: str,
                 neighbourhood_mean: bool = False) -> dict:
    x_tr, y_tr = prep.spectra(TRAIN, neighbourhood_mean)
    x_va, y_va = prep.spectra(VAL, neighbourhood_mean)
    x_te, y_te = prep.spectra(TEST, neighbourhood_mean)
    model, info = BASELINES[name].fit(x_tr, y_tr, x_va, y_va, prep.data.n_classes, prep.seed)
    label = name + ("_spatial_mean" if neighbourhood_mean else "")
    result = _summarise(prep, label, y_te, model.predict(x_te), {"selection": info})
    _save(result, out, tag)
    return result


def run_deep(prep: Prepared, name: str, train_cfg: dict, model_cfg: dict, out: Path,
             tag: str, save_checkpoint: bool = True) -> dict:
    set_seed(prep.seed)
    device = resolve_device(train_cfg.get("device", "auto"))
    log = get_logger(tag, out / "logs" / f"{tag}.log").info
    n = prep.data.n_classes
    channels = prep.spatial.shape[-1]
    model = build_model(name, n, channels, model_cfg)
    train_set = prep.dataset(TRAIN, augment=train_cfg["augment"])
    loss = build_loss(train_cfg["loss"], train_set.labels, n, train_cfg["label_smoothing"])
    log(f"{tag}: {len(train_set)} training pixels on {device}")
    model, history = train_model(model, train_set, prep.dataset(VAL), loss, train_cfg,
                                 device, prep.seed, log)
    with open(out / "logs" / f"{tag}_history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    plot_history(history, out / "figures" / "curves" / f"{tag}.png", tag)
    test_set = prep.dataset(TEST)
    pred = predict_proba(model, test_set, device).argmax(1)
    result = _summarise(prep, name, test_set.labels, pred, {
        "epochs_run": len(history), "training_config": train_cfg, "model_config": model_cfg,
        "parameters": sum(p.numel() for p in model.parameters()), "device": str(device)})
    _save(result, out, tag)
    if save_checkpoint:
        ckpt = out / "checkpoints" / f"{tag}.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_name": name, "model_config": model_cfg, "state_dict": model.state_dict(),
            "n_classes": n, "class_names": list(prep.data.class_names),
            "dataset": prep.data.name, "patch_size": prep.patch_size,
            "protocol": prep.protocol, "seed": prep.seed,
            "normalizer": prep.normalizer.state_dict(), "pca": prep.pca.state_dict(),
            "split": torch.from_numpy(prep.split.copy()),
        }, ckpt)
        log(f"checkpoint: {ckpt}")
    return result
