"""Produce classification maps from a checkpoint (whole image, or a new cube file)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from _common import ROOT, base_parser, load_yaml
from src.data import load_dataset
from src.data.dataset import clean_invalid, load_array
from src.inference.predict import classify_cube, load_checkpoint
from src.utils.visualization import plot_maps


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--cube", help="optional .mat/.npy/.hdr cube with the same bands")
    p.add_argument("--key", help="variable name inside a .mat file")
    args = p.parse_args()
    cfg = load_yaml(args.config)
    model, ckpt = load_checkpoint(args.checkpoint)
    out = ROOT / cfg["results_root"]
    stem = Path(args.checkpoint).stem
    if args.cube:
        cube = clean_invalid(load_array(args.cube, args.key))
        pred, conf = classify_cube(model, ckpt, cube)
        maps = {"Prediction": pred}
        stem += "_" + Path(args.cube).stem
        caption = "New cube: no ground truth, so accuracy is unknown."
    else:
        data = load_dataset(cfg["dataset"], ROOT / cfg["data_root"], cfg["strict_verification"])
        pred, conf = classify_cube(model, ckpt, data.cube)
        split = ckpt["split"].numpy()
        maps = {"Ground truth": data.gt,
                "Test pixels only": np.where(split == 3, pred, 0),
                "All labelled pixels": np.where(data.gt > 0, pred, 0),
                "Whole image": pred}
        caption = ("'All labelled' includes training pixels and 'Whole image' includes unlabelled "
                   "ground; neither is an accuracy estimate.")
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions" / f"{stem}.npz", classes=pred, confidence=conf)
    plot_maps(maps, ckpt["class_names"], out / "figures" / f"map_{stem}.png", caption)
    print(f"Saved predictions and figure for {stem} under {out}")


if __name__ == "__main__":
    main()
