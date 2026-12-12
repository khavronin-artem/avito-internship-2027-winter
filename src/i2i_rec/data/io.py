"""Config loading and IO for the canonical data layer.

All data paths live in ``configs/data.yaml``; nothing is hardcoded here. Paths
are resolved against the repository root, so the code works from any working
directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import polars as pl
from omegaconf import DictConfig, OmegaConf

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_CONFIG_PATH = _PROJECT_ROOT / "configs" / "data.yaml"


def load_config() -> DictConfig:
    """Load the data config.

    Returns:
        Raw/interim paths and enum categories.
    """
    return cast(DictConfig, OmegaConf.load(_CONFIG_PATH))


def _resolve(path: str | Path) -> Path:
    """Resolve a repo-relative path from the config to an absolute path.

    Args:
        path: A path relative to the repository root.

    Returns:
        The absolute path.
    """
    return _PROJECT_ROOT / path


def read_history(cfg: DictConfig) -> pl.LazyFrame:
    """Lazily scan the raw interaction log.

    Args:
        cfg: The data config.

    Returns:
        The raw history as a lazy frame.
    """
    return pl.scan_parquet(_resolve(cfg.raw.history))  # pyrefly: ignore[explicit-any-use]


def read_catalog(cfg: DictConfig) -> pl.LazyFrame:
    """Lazily scan the raw catalog.

    Args:
        cfg: The data config.

    Returns:
        The raw catalog as a lazy frame.
    """
    return pl.scan_parquet(_resolve(cfg.raw.catalog))  # pyrefly: ignore[explicit-any-use]


def write_interactions(interactions: pl.LazyFrame, cfg: DictConfig) -> None:
    """Materialize the cleaned interactions to interim storage.

    Args:
        interactions: The cleaned interactions lazy frame.
        cfg: The data config.
    """
    interactions.sink_parquet(_resolve(cfg.interim.interactions))  # pyrefly: ignore[explicit-any-use]


def write_items(items: pl.LazyFrame, cfg: DictConfig) -> None:
    """Materialize the cleaned items to interim storage.

    Args:
        items: The cleaned items lazy frame.
        cfg: The data config.
    """
    # `items` shadows dict's `.items` method, so it is read by subscript.
    items.sink_parquet(_resolve(cfg.interim["items"]))  # pyrefly: ignore[explicit-any-use]
