"""
YAML configuration loader.

Reads a YAML file and returns a plain dictionary.  Missing keys fall back to
the defaults defined in ``config/default.yaml``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_CONFIG = _PROJECT_ROOT / "config" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML configuration file.

    Parameters
    ----------
    path
        Path to a YAML config file.  When ``None``, the default
        ``config/default.yaml`` is loaded.

    Returns
    -------
    dict
        Merged configuration dictionary.
    """
    defaults = _read_yaml(_DEFAULT_CONFIG)

    if path is None:
        logger.info("Using default configuration (%s)", _DEFAULT_CONFIG)
        return defaults

    overrides = _read_yaml(Path(path))
    merged = {**defaults, **overrides}
    logger.info("Loaded configuration from %s", path)
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path) as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}, got {type(data).__name__}")
    return data
