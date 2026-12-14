"""Build and save both splits, with per-class counts and leakage statistics."""
from __future__ import annotations

import json

import numpy as np

from _common import ROOT, base_parser, load_yaml
from src.data import load_dataset
from src.data.splits import leakage_report, make_split, split_counts
from src.utils.visualization import plot_maps


def main() -> None:
    cfg = load_yaml(base_parser(__doc__).parse_args().config)
    data = load_dataset(cfg["dataset"], ROOT / cfg["data_root"], cfg["strict_verification"])
    processed = ROOT / cfg.get("processed_root", "data/processed")
    processed.mkdir(parents=True, exist_ok=True)
    report = {}
    for protocol in ("pixel", "spatial"):
        for seed in cfg["seeds"]:
            split = make_split(protocol, data.gt, cfg["patch_size"], cfg["split"], seed)
            key = f"{data.name}_{protocol}_seed{seed}"
            np.save(processed / f"{key}.npy", split)
            report[key] = {"counts": split_counts(data.gt, split, data.n_classes),
                           "leakage": leakage_report(split, cfg["patch_size"])}
            if seed == cfg["seeds"][0]:
                maps = {name: np.where(split == s, data.gt, 0)
                        for name, s in (("train", 1), ("validation", 2), ("test", 3))}
                plot_maps(maps, data.class_names,
                          ROOT / cfg["results_root"] / "figures" / f"split_{protocol}.png",
                          f"{protocol} split, seed {seed}")
    out = ROOT / cfg["results_root"] / "metrics" / "splits.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"Saved splits to {processed} and summary to {out}")


if __name__ == "__main__":
    main()
