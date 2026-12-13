"""Point-in-time candidate retrieval and Parquet dataset checks for T-014."""

from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from i2i_rec.personalized import PersonalizedRecommender
from i2i_rec.pipelines.build_ranking import (
    build_cache,
    historical_input,
    submission_input,
)
from i2i_rec.validation.split import DAY_US, HOUR_US, build_split

_T = -DAY_US
_ANCHOR = _T - HOUR_US
_OLD = _T - 7 * HOUR_US
_KEYS = ["request_id", "candidate_item_id"]


@pytest.fixture
def ranking_inputs() -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Create an eligible popular item missed by ID backfill and a cold shard.

    Returns:
        Canonical interactions and catalog.
    """
    ids = [*range(10, 123), 999, 2000, 2001]
    items = pl.DataFrame(
        {
            "item_id": pl.Series(ids, dtype=pl.Int32),
            "microcat_id": pl.Series([1] * len(ids), dtype=pl.Int32),
            "region_id": pl.Series([None] * (len(ids) - 2) + [2, 2], dtype=pl.Int32),
        }
    )
    history = pl.DataFrame(
        [
            (1, 10, "view", _ANCHOR),
            (1, 10, "view", _ANCHOR + 1),
            (1, 11, "view", _OLD),
            (1, 12, "first_text_message", _OLD),
            (2, 10, "view", _OLD),
            (2, 11, "view", _OLD),
            (3, 999, "first_text_message", _OLD),
            (4, 999, "first_text_message", _ANCHOR),
            (1, 999, "first_text_message", _T + 1),
            (5, 2000, "view", _ANCHOR),
        ],
        schema={
            "user_id": pl.Int32,
            "item_id": pl.Int32,
            "event_type": pl.String,
            "ts": pl.Int64,
        },
        orient="row",
    )
    return history.lazy(), items.lazy()


def test_ranker_dataset_backfill_and_label_isolation(
    tmp_path: Path, ranking_inputs: tuple[pl.LazyFrame, pl.LazyFrame]
) -> None:
    """Use strict pre-anchor popularity and retain features across labels/workers."""
    interactions, items = ranking_inputs
    source = historical_input(build_split(interactions, items, _T))
    serial = PersonalizedRecommender(workers=1)
    cache, metrics = build_cache(source, serial, tmp_path, {"inputs": "original"})
    assert build_cache(source, serial, tmp_path, {"inputs": "original"}) == (
        cache,
        metrics,
    )
    assert metrics["candidate_recall_at_100"] == 1
    assert metrics["id_backfill_recall_at_100"] == 0
    rows = pl.read_parquet(cache / "historical.parquet").sort(_KEYS)
    first = rows.filter(
        pl.col("user_id").eq(1) & pl.col("anchor_view_offset_us").eq(_ANCHOR)
    )
    assert first.height == 100
    assert first["candidate_item_id"].is_in([10, 12, 2000, 2001]).sum() == 0
    assert rows.select(*_KEYS).unique().height == rows.height
    popular = rows.filter(pl.col("candidate_item_id").eq(999)).sort(
        "anchor_view_offset_us"
    )
    assert popular["popularity_7d"].to_list() == [1, 2]
    assert popular["label"].to_list() == [True, True]
    assert popular["covisitation_jaccard"].to_list() == [0, 0]
    cold = rows.filter(pl.col("user_id").eq(5))
    assert cold["history_similarity"].null_count() == cold.height == 1
    assert cold["mf_similarity"].null_count() == cold.height
    assert cold["covisitation_jaccard"].to_list() == [0]

    changed_path, _ = build_cache(
        replace(source, labels={}),
        PersonalizedRecommender(workers=2),
        tmp_path,
        {"inputs": "changed"},
    )
    assert changed_path != cache
    changed = pl.read_parquet(changed_path / "historical.parquet").sort(_KEYS)
    assert not changed["label"].any()
    assert_frame_equal(rows.drop("label"), changed.drop("label"))


def test_ranker_dataset_submission_sets(
    tmp_path: Path, ranking_inputs: tuple[pl.LazyFrame, pl.LazyFrame]
) -> None:
    """Publish both request sets without labels and preserve input request IDs."""
    interactions, items = ranking_inputs
    requests = pl.LazyFrame(
        {
            "request_id": ["test"],
            "user_id": [1],
            "anchor_item_id": [10],
            "anchor_view_offset_us": [-HOUR_US],
        },
        schema_overrides={"user_id": pl.Int32, "anchor_item_id": pl.Int32},
    )
    source = submission_input(
        interactions,
        items,
        (requests, requests.with_columns(request_id=pl.lit("extra"))),
    )
    cache, metrics = build_cache(
        source, PersonalizedRecommender(workers=1), tmp_path, {}
    )
    assert metrics["evaluated_requests"] == 0
    for name, request_id in (("main", "test"), ("extra", "extra")):
        rows = pl.read_parquet(cache / f"{name}.parquet")
        assert rows["request_id"].unique().to_list() == [request_id]
        assert "label" not in rows.columns
        assert rows["candidate_item_id"].is_in([10, 12, 999]).sum() == 0
