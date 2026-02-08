"""Smoke tests for the forecasting pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from river import datasets, metrics, time_series

from src.data import load_dataset
from src.models import build_model


def test_load_airline_passengers():
    """Built-in AirlinePassengers dataset streams correctly."""
    stream = load_dataset("airline_passengers")
    first_x, first_y = next(iter(stream))
    assert isinstance(first_x, dict)
    assert isinstance(first_y, (int, float))


def test_build_snarimax():
    """SNARIMAX model builds with default parameters."""
    model = build_model("snarimax")
    assert isinstance(model, time_series.SNARIMAX)


def test_build_holt_winters():
    """Holt-Winters model builds with default parameters."""
    model = build_model("holt_winters")
    assert isinstance(model, time_series.HoltWinters)


def test_build_unknown_raises():
    """Unknown model type raises ValueError."""
    with pytest.raises(ValueError, match="Unknown model_type"):
        build_model("unknown_model")


def test_snarimax_learn_and_forecast():
    """SNARIMAX can learn from data and produce forecasts."""
    model = build_model(
        "snarimax",
        snarimax_params={"p": 3, "d": 1, "q": 0, "m": 1, "sp": 0, "sd": 0, "sq": 0},
    )
    # Train on some data
    for x, y in datasets.AirlinePassengers():
        model.learn_one(y, x)

    forecasts = model.forecast(horizon=3)
    assert len(forecasts) == 3
    assert all(isinstance(v, (int, float)) for v in forecasts)


def test_holt_winters_learn_and_forecast():
    """Holt-Winters can learn from data and produce forecasts."""
    model = build_model("holt_winters")
    for x, y in datasets.AirlinePassengers():
        model.learn_one(y, x)

    forecasts = model.forecast(horizon=3)
    assert len(forecasts) == 3
    assert all(isinstance(v, (int, float)) for v in forecasts)


def test_evaluation_runs():
    """Rolling-origin evaluation completes without error."""
    model = build_model(
        "snarimax",
        snarimax_params={"p": 3, "d": 1, "q": 0, "m": 1, "sp": 0, "sd": 0, "sq": 0},
    )
    metric = time_series.evaluate(
        dataset=datasets.AirlinePassengers(),
        model=model,
        metric=metrics.MAE(),
        horizon=3,
    )
    values = metric.get()
    assert len(values) == 3
    assert all(v >= 0 for v in values)
