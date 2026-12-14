"""Validate the raw files and print dataset statistics."""
from __future__ import annotations

import json

from _common import ROOT, base_parser, load_yaml
from src.data import load_dataset
from src.data.dataset import class_distribution


def main() -> None:
    cfg = load_yaml(base_parser(__doc__).parse_args().config)
    data = load_dataset(cfg["dataset"], ROOT / cfg["data_root"], cfg["strict_verification"])
    counts = class_distribution(data.gt, data.n_classes)
    report = {"dataset": data.name, "shape": list(data.cube.shape), "verified": data.verified,
              "value_range": [float(data.cube.min()), float(data.cube.max())],
              "imbalance_ratio": float(counts.max() / max(counts.min(), 1)),
              "class_counts": dict(zip(data.class_names, counts.tolist())), **data.info}
    out = ROOT / cfg["results_root"] / "metrics" / "dataset_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
