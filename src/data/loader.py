"""
Data loading for time series streams.

Supports River's built-in time series datasets (AirlinePassengers, WaterFlow)
and custom CSV files via ``river.stream.iter_csv``.
"""

from __future__ import annotations

import logging
from typing import Any, Iterator

from river import datasets, stream

logger = logging.getLogger(__name__)

# Built-in dataset registry
_BUILTIN_DATASETS: dict[str, type] = {
    "airline_passengers": datasets.AirlinePassengers,
    "water_flow": datasets.WaterFlow,
}


def load_dataset(
    name_or_path: str,
    *,
    target_column: str | None = None,
    parse_dates: str | None = None,
) -> Iterator[tuple[dict[str, Any], float]]:
    """Load a time series dataset as a stream of ``(x, y)`` tuples.

    Parameters
    ----------
    name_or_path
        Either a built-in dataset key (``"airline_passengers"``,
        ``"water_flow"``) or a filesystem path to a CSV file.
    target_column
        Column name containing the target variable.  Required when
        *name_or_path* is a CSV path; ignored for built-in datasets.
    parse_dates
        Optional column name whose values should be parsed as dates.

    Yields
    ------
    tuple[dict, float]
        Feature dict and target value for each time step.
    """
    key = name_or_path.lower().strip()

    if key in _BUILTIN_DATASETS:
        ds = _BUILTIN_DATASETS[key]()
        logger.info(
            "Loaded built-in dataset '%s' (%d samples)",
            key,
            ds.n_samples,
        )
        yield from ds
        return

    # Treat as CSV path
    if target_column is None:
        raise ValueError(
            f"target_column is required when loading a CSV file (got dataset={name_or_path!r})"
        )

    pd_kwargs: dict[str, str] = {}
    if parse_dates:
        pd_kwargs["parse_dates"] = {parse_dates: "%Y-%m-%d"}

    logger.info("Streaming CSV file '%s' (target=%s)", name_or_path, target_column)
    yield from stream.iter_csv(
        name_or_path,
        target=target_column,
        converters={target_column: float},
        **pd_kwargs,
    )
