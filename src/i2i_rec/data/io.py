"""Config loading and IO for the canonical data layer.

All data paths live in ``configs/data.yaml``; nothing is hardcoded here. Paths
are resolved against the repository root, so the code works from any working
directory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import polars as pl
from omegaconf import DictConfig, OmegaConf

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_CONFIG_PATH = _PROJECT_ROOT / "configs" / "data.yaml"


@dataclass
class RawPaths:
    """Raw parquet locations."""

    history: str = ""
    catalog: str = ""


@dataclass
class InterimPaths:
    """Interim parquet locations."""

    interactions: str = ""
    items: str = ""


@dataclass
class DataConfig:
    """The canonical data layer config (paths and enum categories)."""

    raw: RawPaths = field(default_factory=RawPaths)
    interim: InterimPaths = field(default_factory=InterimPaths)
    event_types: list[str] = field(default_factory=list)


def load_config() -> DataConfig:
    """Load the data config.

    Returns:
        Config with raw/interim paths and enum categories.
    """
    schema = cast(DictConfig, OmegaConf.structured(DataConfig))
    cfg = OmegaConf.merge(schema, OmegaConf.load(_CONFIG_PATH))
    return cast(DataConfig, OmegaConf.to_object(cfg))


def _resolve(path: str) -> Path:
    """Resolve a repo-relative path from the config to an absolute path.

    Args:
        path: A path relative to the repository root.

    Returns:
        The absolute path.
    """
    return _PROJECT_ROOT / path


def read_history(cfg: DataConfig) -> pl.LazyFrame:
    """Lazily scan the raw interaction log.

    Args:
        cfg: The data config.

    Returns:
        The raw history as a lazy frame.
    """
    return pl.scan_parquet(_resolve(cfg.raw.history))


def read_catalog(cfg: DataConfig) -> pl.LazyFrame:
    """Lazily scan the raw catalog.

    Args:
        cfg: The data config.

    Returns:
        The raw catalog as a lazy frame.
    """
    return pl.scan_parquet(_resolve(cfg.raw.catalog))


def write_interactions(interactions: pl.LazyFrame, cfg: DataConfig) -> None:
    """Materialize the cleaned interactions to interim storage.

    Args:
        interactions: The cleaned interactions lazy frame.
        cfg: The data config.
    """
    interactions.sink_parquet(_resolve(cfg.interim.interactions))


def write_items(items: pl.LazyFrame, cfg: DataConfig) -> None:
    """Materialize the cleaned items to interim storage.

    Args:
        items: The cleaned items lazy frame.
        cfg: The data config.
    """
    items.sink_parquet(_resolve(cfg.interim.items))
