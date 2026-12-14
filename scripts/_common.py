"""Shared command-line helpers."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import CONFIG_FOR_MODEL, load_yaml, prepare, run_deep  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=str(ROOT / "configs" / "dataset_config.yaml"))
    return p


def train_cli(model_name: str) -> None:
    p = base_parser(f"Train the {model_name} model")
    p.add_argument("--protocol", choices=["pixel", "spatial"], default="pixel")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, help="override (e.g. 2 for a debugging run)")
    p.add_argument("--batch-size", type=int)
    args = p.parse_args()
    cfg = load_yaml(args.config)
    model_cfg = load_yaml(ROOT / "configs" / CONFIG_FOR_MODEL[model_name])
    train = model_cfg["training"]
    train.update({k: v for k, v in (("epochs", args.epochs), ("batch_size", args.batch_size)) if v})
    prep = prepare(cfg, args.protocol, args.seed)
    tag = f"manual_{model_name}_{args.protocol}_seed{args.seed}"
    res = run_deep(prep, model_name, train, model_cfg["model"], ROOT / cfg["results_root"], tag)
    t = res["test"]
    print(f"TEST OA={t['overall_accuracy']:.4f} AA={t['average_accuracy']:.4f} "
          f"kappa={t['kappa']:.4f} macroF1={t['macro_f1']:.4f}")
