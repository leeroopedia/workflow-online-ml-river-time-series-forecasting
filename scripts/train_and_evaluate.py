#!/usr/bin/env python3
"""
Train and evaluate an online time series forecasting model.

Loads a time series stream, builds a forecaster (SNARIMAX or Holt-Winters),
and runs rolling-origin evaluation using River's time-series evaluation
protocol.

Usage:
    python scripts/train_and_evaluate.py
    python scripts/train_and_evaluate.py --config config/default.yaml
    python scripts/train_and_evaluate.py --config config/airline_holt_winters.yaml
    python scripts/train_and_evaluate.py --model snarimax --dataset airline_passengers --horizon 6
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path so ``src`` is importable.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data import load_dataset
from src.evaluation import iter_evaluate_forecaster
from src.models import build_model
from src.utils import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_and_evaluate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset name or CSV path (overrides config)",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["snarimax", "holt_winters"],
        default=None,
        help="Model type (overrides config)",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Forecast horizon (overrides config)",
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=None,
        help="Print progress every N steps (overrides config)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save per-step forecasts as CSV",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load configuration (defaults + optional file + CLI overrides)
    cfg = load_config(args.config)

    if args.dataset is not None:
        cfg["dataset"] = args.dataset
    if args.model is not None:
        cfg["model_type"] = args.model
    if args.horizon is not None:
        cfg["horizon"] = args.horizon
    if args.print_every is not None:
        cfg["print_every"] = args.print_every
    if args.output is not None:
        cfg["output_file"] = args.output

    logger.info("Configuration: %s", {k: v for k, v in cfg.items() if v is not None})

    # --- Step 1: Load data ---
    dataset = load_dataset(
        cfg["dataset"],
        target_column=cfg.get("csv_target_column"),
        parse_dates=cfg.get("csv_parse_dates"),
    )

    # --- Step 2: Build model ---
    model = build_model(
        cfg["model_type"],
        snarimax_params=cfg.get("snarimax"),
        holt_winters_params=cfg.get("holt_winters"),
    )

    # --- Steps 3-6: Train, forecast, evaluate, adapt ---
    metric = iter_evaluate_forecaster(
        dataset=dataset,
        model=model,
        horizon=cfg.get("horizon", 12),
        grace_period=cfg.get("grace_period"),
        print_every=cfg.get("print_every", 0),
        output_file=cfg.get("output_file"),
    )

    # Print final results
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Model:   {cfg['model_type']}")
    print(f"Dataset: {cfg['dataset']}")
    print(f"Horizon: {cfg.get('horizon', 12)}")
    print(f"Metric:  {metric}")
    print("=" * 60)


if __name__ == "__main__":
    main()
