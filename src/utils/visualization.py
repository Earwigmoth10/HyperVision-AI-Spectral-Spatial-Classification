"""Plots. Every figure is drawn from arrays passed in; nothing is simulated here."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def class_colors(n: int):
    base = list(plt.get_cmap("tab20").colors)
    return [(0.0, 0.0, 0.0)] + [base[i % 20] for i in range(n)]


def false_color(cube: np.ndarray, bands) -> np.ndarray:
    """Three bands mapped to R, G, B with a 2-98 percentile stretch (display only)."""
    rgb = cube[..., [min(b, cube.shape[-1] - 1) for b in bands]].astype(np.float32)
    lo, hi = np.percentile(rgb, (2, 98), axis=(0, 1))
    return np.clip((rgb - lo) / np.maximum(hi - lo, 1e-8), 0, 1)


def plot_image(img, path, title):
    fig, ax = plt.subplots(figsize=(5, 6))
    ax.imshow(img, cmap=None if img.ndim == 3 else "gray")
    ax.set_title(title)
    ax.axis("off")
    _save(fig, path)


def plot_maps(maps: dict, class_names, path, caption: str = ""):
    """Side-by-side label maps; 0 is drawn black."""
    cmap = ListedColormap(class_colors(len(class_names)))
    fig, axes = plt.subplots(1, len(maps), figsize=(4.5 * len(maps), 5), squeeze=False)
    for ax, (title, m) in zip(axes[0], maps.items()):
        ax.imshow(m, cmap=cmap, vmin=0, vmax=len(class_names), interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    handles = [Patch(color=c, label=n) for c, n in
               zip(class_colors(len(class_names)), ["Black: unlabelled/excluded", *class_names])]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.92, 0.5), fontsize=8)
    if caption:
        fig.text(0.5, 0.02, caption, ha="center", fontsize=8)
    _save(fig, path)


def plot_bars(names, values, path, title, ylabel, errors=None):
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(names)), 4))
    ax.bar(range(len(names)), values, yerr=errors, capsize=3)
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    _save(fig, path)


def plot_lines(x, series: dict, path, title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, y in series.items():
        ax.plot(x, y, label=label, linewidth=1.2)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.legend(fontsize=7, ncol=2)
    _save(fig, path)


def plot_heatmap(matrix, path, title, labels=None, cmap="viridis", vmin=None, vmax=None,
                 xlabel="", ylabel=""):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax)
    if labels is not None:
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.colorbar(im, ax=ax, shrink=0.8)
    _save(fig, path)


def plot_confusion(cm, class_names, path, title):
    cm = np.asarray(cm, float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    plot_heatmap(norm, path, title + " (row-normalised)", class_names, "Blues", 0, 1,
                 "Predicted", "True")


def plot_history(history, path, title):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, key in zip(axes[:2], ("loss", "accuracy")):
        ax.plot(epochs, [h[f"train_{key}"] for h in history], label="train")
        ax.plot(epochs, [h[f"val_{key}"] for h in history], label="validation")
        ax.set(xlabel="epoch", ylabel=key)
        ax.legend()
    axes[2].plot(epochs, [h["learning_rate"] for h in history])
    axes[2].set(xlabel="epoch", ylabel="learning rate", yscale="log")
    fig.suptitle(title)
    _save(fig, path)
