"""
Factory for constructing River time-series forecasting models.

Supports SNARIMAX and Holt-Winters with configuration dictionaries.
"""

from __future__ import annotations

import logging
from typing import Any

from river import time_series

logger = logging.getLogger(__name__)


def build_model(
    model_type: str,
    *,
    snarimax_params: dict[str, Any] | None = None,
    holt_winters_params: dict[str, Any] | None = None,
) -> time_series.base.Forecaster:
    """Build a forecasting model from configuration.

    Parameters
    ----------
    model_type
        ``"snarimax"`` or ``"holt_winters"``.
    snarimax_params
        Keyword arguments forwarded to :class:`river.time_series.SNARIMAX`.
    holt_winters_params
        Keyword arguments forwarded to :class:`river.time_series.HoltWinters`.

    Returns
    -------
    Forecaster
        A configured River forecaster instance.

    Raises
    ------
    ValueError
        If *model_type* is not recognized.
    """
    model_type = model_type.lower().strip()

    if model_type == "snarimax":
        params = snarimax_params or {}
        model = time_series.SNARIMAX(
            p=params.get("p", 12),
            d=params.get("d", 1),
            q=params.get("q", 0),
            m=params.get("m", 12),
            sp=params.get("sp", 0),
            sd=params.get("sd", 1),
            sq=params.get("sq", 0),
        )
        logger.info(
            "Built SNARIMAX(p=%d, d=%d, q=%d, m=%d, sp=%d, sd=%d, sq=%d)",
            model.p, model.d, model.q, model.m, model.sp, model.sd, model.sq,
        )
        return model

    if model_type == "holt_winters":
        params = holt_winters_params or {}
        model = time_series.HoltWinters(
            alpha=params.get("alpha", 0.3),
            beta=params.get("beta", 0.1),
            gamma=params.get("gamma", 0.6),
            seasonality=params.get("seasonality", 12),
            multiplicative=params.get("multiplicative", True),
        )
        logger.info(
            "Built HoltWinters(alpha=%.2f, beta=%s, gamma=%s, seasonality=%d, multiplicative=%s)",
            model.alpha,
            model.beta,
            model.gamma,
            model.seasonality,
            model.multiplicative,
        )
        return model

    raise ValueError(
        f"Unknown model_type {model_type!r}. Choose 'snarimax' or 'holt_winters'."
    )
