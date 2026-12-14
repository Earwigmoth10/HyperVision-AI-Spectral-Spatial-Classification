"""Train/validation/test protocols.

Splits are returned as maps with 0 = not used, 1 = train, 2 = validation, 3 = test.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter

TRAIN, VAL, TEST = 1, 2, 3


def stratified_pixel_split(gt: np.ndarray, train_fraction: float, val_fraction: float,
                           seed: int) -> np.ndarray:
    """Protocol A: random per-class split of labelled pixels.

    Neighbouring pixels (and overlapping patches) end up in different sets, so accuracy
    under this protocol is optimistic.
    """
    if not (0 < train_fraction and 0 <= val_fraction and train_fraction + val_fraction < 1):
        raise ValueError("Fractions must satisfy 0 < train, 0 <= val, train + val < 1")
    rng = np.random.default_rng(seed)
    out = np.zeros(gt.shape, dtype=np.uint8).ravel()
    flat = gt.ravel()
    for c in np.unique(flat[flat > 0]):
        idx = rng.permutation(np.flatnonzero(flat == c))
        n_train = max(1, int(round(train_fraction * len(idx))))
        n_val = max(1, int(round(val_fraction * len(idx)))) if val_fraction > 0 else 0
        out[idx[:n_train]] = TRAIN
        out[idx[n_train:n_train + n_val]] = VAL
        out[idx[n_train + n_val:]] = TEST
    return out.reshape(gt.shape)


def _apply_buffer(split: np.ndarray, patch_size: int) -> np.ndarray:
    """Drop pixels whose patch would overlap a patch from a higher-priority split.

    Two p x p patches overlap when their centres are within p-1 rows AND columns.
    Priority is test > validation > train, so the test region is never shrunk.
    """
    out = split.copy()
    window = 2 * patch_size - 1
    for keep, drop in ((TEST, (VAL, TRAIN)), (VAL, (TRAIN,))):
        near = maximum_filter((out == keep).astype(np.uint8), size=window, mode="constant")
        for d in drop:
            out[(out == d) & (near > 0)] = 0
    return out


def spatial_block_split(gt: np.ndarray, patch_size: int, train_fraction: float,
                        val_fraction: float, seed: int, block_size: int = 20,
                        trials: int = 500) -> np.ndarray:
    """Protocol B: whole square blocks go to one split, separated by a buffer.

    Many random block assignments are tried and the one with the best class coverage is
    kept. Labels are used only to choose the partition; no model output is involved.
    Block fractions are larger than pixel fractions because the buffer removes pixels.
    """
    rng = np.random.default_rng(seed)
    h, w = gt.shape
    rows, cols = np.arange(h) // block_size, np.arange(w) // block_size
    block_id = rows[:, None] * (cols.max() + 1) + cols[None, :]
    n_blocks = int(block_id.max()) + 1
    classes = np.unique(gt[gt > 0])
    train_blocks = max(1, int(round(max(train_fraction * 3, 0.3) * n_blocks)))
    val_blocks = max(1, int(round(max(val_fraction * 1.5, 0.15) * n_blocks)))
    if train_blocks + val_blocks >= n_blocks:
        raise ValueError("Too few blocks; reduce block_size")
    best, best_score = None, (-1.0,)
    for _ in range(trials):
        order = rng.permutation(n_blocks)
        assign = np.full(n_blocks, TEST, dtype=np.uint8)
        assign[order[:train_blocks]] = TRAIN
        assign[order[train_blocks:train_blocks + val_blocks]] = VAL
        cand = _apply_buffer(np.where(gt > 0, assign[block_id], 0).astype(np.uint8), patch_size)
        present = {s: np.isin(classes, gt[cand == s]) for s in (TRAIN, VAL, TEST)}
        score = (int((present[TRAIN] & present[TEST]).sum()), int(present[TRAIN].sum()),
                 int(present[VAL].sum()), int((cand > 0).sum()))
        if score > best_score:
            best, best_score = cand, score
    return best


def make_split(protocol: str, gt: np.ndarray, patch_size: int, cfg: dict, seed: int,
               train_fraction: float | None = None) -> np.ndarray:
    """Build the split for 'pixel' or 'spatial'."""
    tf = cfg["train_fraction"] if train_fraction is None else train_fraction
    if protocol == "pixel":
        return stratified_pixel_split(gt, tf, cfg["val_fraction"], seed)
    if protocol != "spatial":
        raise ValueError("protocol must be 'pixel' or 'spatial'")
    split = spatial_block_split(gt, patch_size, cfg["train_fraction"], cfg["val_fraction"],
                                seed, cfg["block_size"], cfg["search_trials"])
    if train_fraction is not None and train_fraction < 1:
        # Limited-sample experiments: keep a fraction of the spatial training region.
        rng = np.random.default_rng(seed)
        flat, labels = split.ravel(), gt.ravel()
        for c in np.unique(labels[flat == TRAIN]):
            idx = rng.permutation(np.flatnonzero((flat == TRAIN) & (labels == c)))
            keep = max(1, int(round(train_fraction * len(idx))))
            flat[idx[keep:]] = 0
    return split


def leakage_report(split: np.ndarray, patch_size: int) -> dict:
    """Fraction of test pixels that fall inside, or whose patch overlaps, training patches."""
    test = split == TEST
    train = (split == TRAIN).astype(np.uint8)
    inside = maximum_filter(train, size=patch_size, mode="constant") > 0
    overlap = maximum_filter(train, size=2 * patch_size - 1, mode="constant") > 0
    n = max(int(test.sum()), 1)
    return {
        "test_pixels_inside_train_patches": float((inside & test).sum() / n),
        "test_patches_overlapping_train_patches": float((overlap & test).sum() / n),
    }


def split_counts(gt: np.ndarray, split: np.ndarray, n_classes: int) -> dict:
    return {name: np.bincount(gt[split == s], minlength=n_classes + 1)[1:].tolist()
            for name, s in (("train", TRAIN), ("val", VAL), ("test", TEST))}
