"""Tests for the canonical data layer cleaning stages."""

from __future__ import annotations

import polars as pl
import pytest
from hydra import compose, initialize_config_dir
from hydra.errors import ConfigCompositionException
from omegaconf import OmegaConf

from i2i_rec.config import DataConfig, ValidationConfig, read_section
from i2i_rec.data.clean import clean_interactions, clean_items
from i2i_rec.data.io import PROJECT_ROOT

EVENT_TYPES = ["view", "favorite", "first_text_message"]

TS_28D = -28 * 24 * 3600 * 1_000_000  # -28 days in microseconds.
TS_1S = -1_000_000  # -1 second in microseconds.


@pytest.fixture
def history() -> pl.LazyFrame:
    """A small interaction log with duplicates, an orphan item, and extra columns.

    Returns:
        The fixture as a lazy frame.
    """
    return pl.DataFrame(
        {
            "user_id": [1, 2, 1, -3, 1],
            "item_id": [10, 20, 10, 30, 10],
            "event_type": [
                "view",
                "favorite",
                "view",
                "first_text_message",
                "view",
            ],
            "event_time_offset_us": [TS_28D, -2_000_000, TS_28D, TS_1S, TS_28D],
            "microcat_id": [100, 200, 100, 300, 999],
            "location_id": [1, 2, 1, 3, 9],
            "region_id": [5, 6, 5, 7, 8],
        }
    ).lazy()


@pytest.fixture
def catalog() -> pl.LazyFrame:
    """A small catalog with a null region and an item absent from the history.

    Returns:
        The fixture as a lazy frame.
    """
    return pl.DataFrame(
        {
            "item_id": [10, 20, 40],
            "microcat_id": [100, 200, 400],
            "location_id": [1, 2, 4],
            "region_id": [5, 6, None],
        }
    ).lazy()


def test_clean_interactions_schema(history: pl.LazyFrame) -> None:
    """The output has the canonical columns with the canonical dtypes."""
    out = clean_interactions(history, EVENT_TYPES)
    schema = out.collect_schema()
    assert list(schema.keys()) == ["user_id", "item_id", "event_type", "ts"]
    assert schema["user_id"] == pl.Int32
    assert schema["item_id"] == pl.Int32
    assert schema["event_type"] == pl.Enum(EVENT_TYPES)
    assert schema["ts"] == pl.Int64


def test_clean_interactions_normalizes_dtypes() -> None:
    """Int64 input columns are narrowed to Int32 without losing values."""
    history = pl.DataFrame(
        {
            "user_id": [1, -2],
            "item_id": [10, 20],
            "event_type": ["view", "favorite"],
            "event_time_offset_us": [-2_000_000_000_000, TS_1S],
        }
    ).lazy()
    history = history.with_columns(
        pl.col("user_id").cast(pl.Int64),
        pl.col("item_id").cast(pl.Int64),
        pl.col("event_time_offset_us").cast(pl.Int64),
    )
    out = clean_interactions(history, EVENT_TYPES).collect()
    assert out.schema["user_id"] == pl.Int32
    assert out.schema["item_id"] == pl.Int32
    assert out["user_id"].to_list() == [1, -2]
    assert out["item_id"].to_list() == [10, 20]
    assert out["ts"].to_list() == [-2_000_000_000_000, TS_1S]


def test_clean_interactions_enum_values(history: pl.LazyFrame) -> None:
    """event_type only ever holds the three valid categories."""
    out = clean_interactions(history, EVENT_TYPES).collect()
    assert set(out["event_type"].to_list()) <= set(EVENT_TYPES)


def test_clean_interactions_rejects_unknown_event_type() -> None:
    """An unknown event type fails loudly instead of being silently dropped."""
    history = pl.DataFrame(
        {
            "user_id": [1],
            "item_id": [10],
            "event_type": ["unknown"],
            "event_time_offset_us": [TS_1S],
        }
    ).lazy()
    with pytest.raises(pl.exceptions.InvalidOperationError):
        _ = clean_interactions(history, EVENT_TYPES).collect()


def test_clean_interactions_ts_range(history: pl.LazyFrame) -> None:
    """Timestamps stay within [-28 days, -1 second]."""
    out = clean_interactions(history, EVENT_TYPES).collect()
    ts = out["ts"].to_list()
    assert min(ts) >= TS_28D
    assert max(ts) <= TS_1S


def test_clean_interactions_ts_before_cutoff(history: pl.LazyFrame) -> None:
    """All timestamps are strictly before the collection-moment cutoff (0)."""
    out = clean_interactions(history, EVENT_TYPES).collect()
    assert (out["ts"] < 0).all()


def test_clean_interactions_dedup(history: pl.LazyFrame) -> None:
    """Exact duplicates collapse to a single row."""
    out = clean_interactions(history, EVENT_TYPES).collect()
    assert out.height == 3
    # The three (1, 10, view, TS_28D) rows become one.
    assert out.filter(pl.col("user_id") == 1).height == 1


def test_clean_interactions_keeps_orphans(
    history: pl.LazyFrame, catalog: pl.LazyFrame
) -> None:
    """Events whose item is absent from the catalog are kept."""
    catalog_ids = catalog.select("item_id").collect()["item_id"].to_list()
    out = clean_interactions(history, EVENT_TYPES).collect()
    orphans = out.filter(~pl.col("item_id").is_in(catalog_ids))
    assert orphans.height == 1
    assert orphans["item_id"].to_list() == [30]


def test_clean_interactions_keeps_all_events(history: pl.LazyFrame) -> None:
    """No cutoff is applied: every event survives cleaning (after dedup)."""
    out = clean_interactions(history, EVENT_TYPES).collect()
    assert out.height == 3
    assert sorted(out["event_type"].to_list()) == sorted(EVENT_TYPES)


def test_clean_items_schema(catalog: pl.LazyFrame) -> None:
    """Items have the canonical columns and dtypes."""
    out = clean_items(catalog)
    schema = out.collect_schema()
    assert list(schema.keys()) == ["item_id", "microcat_id", "region_id", "location_id"]
    assert schema["item_id"] == pl.Int32
    assert schema["microcat_id"] == pl.Int32
    assert schema["region_id"] == pl.Int32
    assert schema["location_id"] == pl.Int32


def test_clean_items_keeps_null_region(catalog: pl.LazyFrame) -> None:
    """A missing region_id stays null (a valid, filterable value)."""
    out = clean_items(catalog).collect()
    assert out.height == 3
    assert out["region_id"].null_count() == 1


def test_load_config() -> None:
    """The data config deserializes to the repo-relative paths and categories."""
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs")):
        cfg = compose(config_name="run")
    assert read_section(cfg, "data", DataConfig).event_types == EVENT_TYPES
    assert read_section(cfg, "validation", ValidationConfig).days == [7, 14, 21]
    assert OmegaConf.to_container(cfg) == {
        "model": {"_target_": "???"},
        "model_variant": None,
        "run_label": None,
        "answers_dir": None,
        "ranking_dir": None,
        "ranking_submission": False,
        "include_extra": False,
        "validation_run_id": None,
        "validation": {
            "days": [7, 14, 21],
            "request_hours": 6,
            "label_hours": 24,
            "candidate_depths": [],
        },
        "data": {
            "raw": {
                "history": "data/raw/history.parquet",
                "catalog": "data/raw/catalog.parquet",
                "requests": "data/raw/requests.parquet",
                "requests_extra": "data/raw/requests_extra.parquet",
            },
            "interim": {
                "interactions": "data/interim/interactions.parquet",
                "items": "data/interim/items.parquet",
            },
            "event_types": EVENT_TYPES,
        },
    }


@pytest.mark.parametrize(
    "override",
    ["validation.days=[1.5]", "validation.days=[true]", "validation.label_hours=wrong"],
)
def test_config_rejects_invalid_types(override: str) -> None:
    """Reject malformed values during Hydra composition, before a pipeline runs."""
    with (
        initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs")),
        pytest.raises(ConfigCompositionException, match="Error merging override"),
    ):
        _ = compose(config_name="run", overrides=[override])
