"""Evaluate a checkpoint on its own test split."""
from __future__ import annotations

import json
from pathlib import Path

from _common import ROOT, base_parser, load_yaml
from src.data import load_dataset
from src.evaluation.evaluate import evaluate_checkpoint
from src.inference.predict import load_checkpoint
from src.utils.visualization import plot_confusion


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("checkpoint")
    args = p.parse_args()
    cfg = load_yaml(args.config)
    data = load_dataset(cfg["dataset"], ROOT / cfg["data_root"], cfg["strict_verification"])
    model, ckpt = load_checkpoint(args.checkpoint)
    metrics = evaluate_checkpoint(model, ckpt, data)
    out = ROOT / cfg["results_root"]
    stem = Path(args.checkpoint).stem
    (out / "metrics" / f"eval_{stem}.json").write_text(json.dumps(metrics, indent=1))
    plot_confusion(metrics["confusion_matrix"], data.class_names,
                   out / "figures" / f"confusion_{stem}.png", stem)
    for k in ("overall_accuracy", "average_accuracy", "kappa", "macro_f1"):
        print(f"{k}: {metrics[k]:.4f}")


if __name__ == "__main__":
    main()
