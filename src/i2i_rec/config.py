"""Schemas for Hydra's data and validation configuration."""

from __future__ import annotations

from dataclasses import dataclass, field

from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf


@dataclass
class RawPaths:
    """Raw input datasets."""

    history: str
    catalog: str
    requests: str
    requests_extra: str


@dataclass
class InterimPaths:
    """Canonical Parquet tables."""

    interactions: str
    items: str


@dataclass
class DataConfig:
    """Data paths and canonical event categories."""

    raw: RawPaths
    interim: InterimPaths
    event_types: list[str]


@dataclass
class ValidationConfig:
    """Cutoffs in days, window lengths in hours, and optional shortlist depths."""

    days: list[int]
    request_hours: int
    label_hours: int
    candidate_depths: list[int] = field(default_factory=list)


ConfigStore.instance().store(group="schema", name="data", node=DataConfig)
ConfigStore.instance().store(group="schema", name="validation", node=ValidationConfig)


def read_section[T](cfg: DictConfig, name: str, schema: type[T]) -> T:
    """Materialize a schema-backed Hydra section at the entry point.

    Returns:
        A dataclass instance with interpolations resolved.

    Raises:
        TypeError: If the section was not composed against the expected schema.
    """
    section: object = cfg[name]
    if isinstance(section, DictConfig):
        settings = OmegaConf.to_object(section)
        if isinstance(settings, schema):
            return settings
    message = f"Expected {name} to use the {schema.__name__} schema"
    raise TypeError(message)
