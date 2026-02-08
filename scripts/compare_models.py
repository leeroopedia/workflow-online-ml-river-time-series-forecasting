#!/usr/bin/env python3
"""
Compare SNARIMAX and Holt-Winters on the same dataset.

Trains both models on the same data and prints side-by-side evaluation
metrics so you can choose the best forecaster for your use case.

Usage:
    python scripts/compare_models.py
    python scripts/compare_models.py --dataset airline_passengers --horizon 12
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from river import metrics, time_series

from src.data import load_dataset
from src.models import build_model
from src.utils import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("compare_models")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    return parser.parse_args()


def run_evaluation(
    model_type: str,
    cfg: dict,
    horizon: int,
) -> time_series.HorizonMetric:
    """Train and evaluate a single model configuration."""
    dataset = load_dataset(
        cfg["dataset"],
        target_column=cfg.get("csv_target_column"),
        parse_dates=cfg.get("csv_parse_dates"),
    )
    model = build_model(
        model_type,
        snarimax_params=cfg.get("snarimax"),
        holt_winters_params=cfg.get("holt_winters"),
    )
    return time_series.evaluate(
        dataset=dataset,
        model=model,
        metric=metrics.MAE(),
        horizon=horizon,
        grace_period=cfg.get("grace_period"),
    )


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.dataset is not None:
        cfg["dataset"] = args.dataset
    if args.horizon is not None:
        cfg["horizon"] = args.horizon

    horizon = cfg.get("horizon", 12)

    print(f"\nDataset: {cfg['dataset']}")
    print(f"Horizon: {horizon}\n")
    print("=" * 70)

    for model_type in ["snarimax", "holt_winters"]:
        logger.info("Evaluating %s ...", model_type)
        metric = run_evaluation(model_type, cfg, horizon)

        print(f"\n  {model_type.upper()}")
        print(f"  {'-' * 50}")
        print(f"  {metric}")

        mae_values = metric.get()
        if mae_values:
            avg_mae = sum(mae_values) / len(mae_values)
            print(f"  Average MAE across horizon: {avg_mae:.4f}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
