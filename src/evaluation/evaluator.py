"""
Evaluation protocol for online time series forecasters.

Wraps River's ``time_series.evaluate`` and ``time_series.iter_evaluate`` with
logging and optional CSV export of per-step results.
"""

from __future__ import annotations

import csv
import logging
import statistics
from pathlib import Path
from typing import Any, Iterator

from river import metrics, time_series

logger = logging.getLogger(__name__)


def _make_metric() -> metrics.MAE:
    """Return the default regression metric used for evaluation."""
    return metrics.MAE()


def evaluate_forecaster(
    dataset: Iterator[tuple[dict[str, Any], float]],
    model: time_series.base.Forecaster,
    *,
    horizon: int = 12,
    grace_period: int | None = None,
) -> time_series.HorizonMetric:
    """Run a full rolling-origin evaluation and return the final metric.

    Parameters
    ----------
    dataset
        Stream of ``(x, y)`` tuples.
    model
        A configured :class:`~river.time_series.base.Forecaster`.
    horizon
        Number of steps ahead to forecast at each evaluation point.
    grace_period
        Number of initial observations used only for training (no metric
        updates).  Defaults to *horizon* when ``None``.

    Returns
    -------
    HorizonMetric
        Per-horizon MAE values accessible via ``.get()``.
    """
    metric = time_series.evaluate(
        dataset=dataset,
        model=model,
        metric=_make_metric(),
        horizon=horizon,
        grace_period=grace_period,
    )
    logger.info("Final evaluation metric:\n%s", metric)
    return metric


def iter_evaluate_forecaster(
    dataset: Iterator[tuple[dict[str, Any], float]],
    model: time_series.base.Forecaster,
    *,
    horizon: int = 12,
    grace_period: int | None = None,
    print_every: int = 0,
    output_file: str | Path | None = None,
) -> time_series.HorizonMetric:
    """Iterative evaluation with optional progress printing and CSV export.

    Parameters
    ----------
    dataset
        Stream of ``(x, y)`` tuples.
    model
        A configured forecaster.
    horizon
        Forecast horizon.
    grace_period
        Warmup samples.
    print_every
        Print the current metric every *print_every* steps.  ``0`` disables
        progress printing.
    output_file
        Optional path to a CSV file where per-step forecasts are written.

    Returns
    -------
    HorizonMetric
        Final per-horizon MAE.
    """
    csv_writer = None
    csv_fh = None

    if output_file is not None:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        csv_fh = open(output_path, "w", newline="")
        csv_writer = csv.writer(csv_fh)
        csv_writer.writerow(["step", "y_true", "y_pred_h1", "metric"])

    step = 0
    metric = None

    try:
        for x, y, y_pred, horizon_metric in time_series.iter_evaluate(
            dataset=dataset,
            model=model,
            metric=_make_metric(),
            horizon=horizon,
            grace_period=grace_period,
        ):
            step += 1
            metric = horizon_metric

            if csv_writer is not None and y_pred:
                mae_values = horizon_metric.get()
                csv_writer.writerow([
                    step,
                    y,
                    f"{y_pred[0]:.4f}",
                    f"{mae_values[0]:.4f}" if mae_values else "",
                ])

            if print_every > 0 and step % print_every == 0:
                logger.info("Step %d | %s", step, horizon_metric)

    finally:
        if csv_fh is not None:
            csv_fh.close()
            logger.info("Forecasts written to %s", output_file)

    if metric is not None:
        logger.info("Final metric after %d steps:\n%s", step, metric)

    return metric
