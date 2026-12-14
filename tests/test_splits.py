"""Leakage checks on synthetic label maps."""
import numpy as np

from conftest import synthetic_scene
from src.data.splits import (TEST, TRAIN, VAL, leakage_report, spatial_block_split,
                             stratified_pixel_split)

GT = synthetic_scene(80, 80)[1]


def test_pixel_split_is_stratified_disjoint_reproducible():
    s = stratified_pixel_split(GT, 0.1, 0.1, seed=1)
    assert np.array_equal(s, stratified_pixel_split(GT, 0.1, 0.1, seed=1))
    assert (s > 0).sum() == (GT > 0).sum()
    for c in range(1, 5):
        assert abs((s[GT == c] == TRAIN).mean() - 0.1) < 0.01


def test_pixel_split_leaks():
    assert leakage_report(stratified_pixel_split(GT, 0.1, 0.1, 0), 7)[
        "test_pixels_inside_train_patches"] > 0.5


def test_spatial_split_patches_never_overlap():
    patch = 5
    s = spatial_block_split(GT, patch, 0.1, 0.1, seed=0, block_size=20, trials=20)
    coords = {k: np.argwhere(s == k) for k in (TRAIN, VAL, TEST)}
    assert all(len(v) for v in coords.values())
    for a, b in ((TRAIN, VAL), (TRAIN, TEST), (VAL, TEST)):
        gap = np.abs(coords[a][:, None, :] - coords[b][None, :, :]).max(-1).min()
        assert gap >= patch
    assert leakage_report(s, patch)["test_patches_overlapping_train_patches"] == 0
