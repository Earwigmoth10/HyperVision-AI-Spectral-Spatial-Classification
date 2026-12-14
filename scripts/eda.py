"""Exploratory analysis figures and statistics.

Uses the whole scene and its labels for description only; nothing here is fed to a model.
"""
from __future__ import annotations

import json

import numpy as np
from scipy.ndimage import sobel, uniform_filter

from _common import ROOT, base_parser, load_yaml
from src.data import DATASETS, load_dataset
from src.data.dataset import class_distribution
from src.utils import visualization as viz


def main() -> None:
    cfg = load_yaml(base_parser(__doc__).parse_args().config)
    data = load_dataset(cfg["dataset"], ROOT / cfg["data_root"], cfg["strict_verification"])
    fig = ROOT / cfg["results_root"] / "figures" / "eda"
    cube, gt, names = data.cube, data.gt, data.class_names
    bands = np.arange(data.n_bands)
    flat = cube.reshape(-1, data.n_bands).astype(np.float64)

    viz.plot_image(viz.false_color(cube, DATASETS[data.name].SPEC.false_color_bands),
                   fig / "false_color.png", "False-colour composite (3 bands, display only)")
    viz.plot_maps({"Ground truth": gt}, names, fig / "ground_truth.png")
    counts = class_distribution(gt, data.n_classes)
    viz.plot_bars(names, counts, fig / "class_distribution.png", "Labelled pixels per class",
                  "pixels")
    viz.plot_lines(bands, {"mean": flat.mean(0), "std": flat.std(0)}, fig / "band_statistics.png",
                   "Band-wise statistics", "band index", "digital value")
    spectra = {n: cube[gt == i + 1].mean(0) for i, n in enumerate(names) if counts[i]}
    viz.plot_lines(bands, spectra, fig / "class_signatures.png", "Mean spectrum per class",
                   "band index (not wavelength)", "digital value")
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nan_to_num(np.corrcoef(flat.T))
    viz.plot_heatmap(corr, fig / "band_correlation.png", "Band-to-band correlation",
                     cmap="coolwarm", vmin=-1, vmax=1, xlabel="band", ylabel="band")
    hist, edges = np.histogram(flat, bins=100)
    viz.plot_lines(edges[:-1], {"all bands": hist}, fig / "value_histogram.png",
                   "Distribution of spectral values", "value", "count")
    for b in (10, data.n_bands // 2, data.n_bands - 10):
        viz.plot_image(cube[..., b], fig / f"band_{b}.png", f"Band {b}")

    mean_img = cube.mean(-1)
    texture = np.sqrt(np.maximum(uniform_filter(mean_img ** 2, 5) - uniform_filter(mean_img, 5) ** 2, 0))
    edges_img = np.hypot(sobel(mean_img, 0), sobel(mean_img, 1))
    viz.plot_image(texture, fig / "texture_std5.png", "Local std (5x5) of mean band")
    viz.plot_image(edges_img, fig / "edges_sobel.png", "Sobel edge magnitude of mean band")
    r = cfg["patch_size"] // 2
    rgb = viz.false_color(cube, DATASETS[data.name].SPEC.false_color_bands)
    tiles = []
    for c in range(1, data.n_classes + 1):
        inner = [(y, x) for y, x in np.argwhere(gt == c)
                 if r <= y < gt.shape[0] - r and r <= x < gt.shape[1] - r]
        if inner:
            y, x = inner[len(inner) // 2]
            tiles.append(rgb[y - r:y + r + 1, x - r:x + r + 1])
    viz.plot_image(np.concatenate(tiles, 1), fig / "example_patches.png",
                   f"One {cfg['patch_size']}x{cfg['patch_size']} patch per class (class order)")

    same = [float((gt[:, 1:][gt[:, :-1] == c] == c).mean()) if (gt[:, :-1] == c).any() else None
            for c in range(1, data.n_classes + 1)]
    mean_sig = np.stack(list(spectra.values()))
    unit = mean_sig / np.linalg.norm(mean_sig, axis=1, keepdims=True)
    angle = np.degrees(np.arccos(np.clip(unit @ unit.T, -1, 1)))
    np.fill_diagonal(angle, np.inf)
    keys = list(spectra)
    i, j = np.unravel_index(np.argmin(angle), angle.shape)
    eig = np.linalg.eigvalsh(np.cov(flat.T))[::-1]
    cumulative = np.cumsum(eig) / eig.sum()
    stats = {
        "adjacent_band_correlation_mean": float(np.mean(np.diag(corr, 1))),
        "components_for_99_percent_variance": int(np.searchsorted(cumulative, 0.99) + 1),
        "most_similar_class_pair": [keys[i], keys[j]],
        "their_spectral_angle_degrees": float(angle[i, j]),
        "right_neighbour_same_class_fraction": dict(zip(names, same)),
    }
    out = ROOT / cfg["results_root"] / "metrics" / "eda.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
