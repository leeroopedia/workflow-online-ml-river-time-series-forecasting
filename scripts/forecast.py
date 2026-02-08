#!/usr/bin/env python3
"""
Train on an entire dataset and produce a multi-step-ahead forecast.

This script trains a forecaster on the full dataset incrementally (without
evaluation) and then outputs a forecast for a given horizon.

Usage:
    python scripts/forecast.py
    python scripts/forecast.py --config config/default.yaml --horizon 24
    python scripts/forecast.py --model holt_winters --dataset airline_passengers --horizon 12
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data import load_dataset
from src.models import build_model
from src.utils import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("forecast")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to a YAML configuration file",
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="Dataset name or CSV path (overrides config)",
    )
    parser.add_argument(
        "--model", type=str, choices=["snarimax", "holt_winters"], default=None,
        help="Model type (overrides config)",
    )
    parser.add_argument(
        "--horizon", type=int, default=None,
        help="Forecast horizon (overrides config)",
    )
    parser.add_argument(
        "--format", type=str, choices=["text", "json"], default="text",
        help="Output format",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.dataset is not None:
        cfg["dataset"] = args.dataset
    if args.model is not None:
        cfg["model_type"] = args.model
    if args.horizon is not None:
        cfg["horizon"] = args.horizon

    horizon = cfg.get("horizon", 12)

    # Load data
    dataset = load_dataset(
        cfg["dataset"],
        target_column=cfg.get("csv_target_column"),
        parse_dates=cfg.get("csv_parse_dates"),
    )

    # Build model
    model = build_model(
        cfg["model_type"],
        snarimax_params=cfg.get("snarimax"),
        holt_winters_params=cfg.get("holt_winters"),
    )

    # Train on all data
    n_samples = 0
    for x, y in dataset:
        model.learn_one(y, x)
        n_samples += 1

    logger.info("Trained on %d observations", n_samples)

    # Produce forecast
    forecasts = model.forecast(horizon=horizon)
    logger.info("Generated %d-step forecast", horizon)

    if args.format == "json":
        result = {
            "model": cfg["model_type"],
            "dataset": cfg["dataset"],
            "n_training_samples": n_samples,
            "horizon": horizon,
            "forecasts": [round(f, 4) for f in forecasts],
        }
        print(json.dumps(result, indent=2))
    else:
        print(f"\nModel:   {cfg['model_type']}")
        print(f"Dataset: {cfg['dataset']} ({n_samples} samples)")
        print(f"Horizon: {horizon} steps ahead\n")
        print("Forecasts:")
        for i, val in enumerate(forecasts, start=1):
            print(f"  +{i:>2d}: {val:>12.4f}")


if __name__ == "__main__":
    main()
