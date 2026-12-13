"""Checks for the optional point-in-time popularity feature."""

from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from i2i_rec.models import PredictionBatch, TrainingSnapshot
from i2i_rec.pipelines.build_popularity import write_interaction_popularity
from i2i_rec.popularity import PopularityRecommender
from i2i_rec.popularity_features import add_popularity, build_popularity_index
from i2i_rec.validation.split import DAY_US

_WEEK = 7 * DAY_US
_MESSAGE = "first_text_message"


@pytest.fixture
def interactions() -> pl.DataFrame:
    """Provide simultaneous messages, a different event type and a cold item.

    Returns:
        Canonical interaction rows in the order used by the expected scores.
    """
    return pl.DataFrame(
        {
            "user_id": [1, 2, 3, 1, 4, 2, 1],
            "item_id": [-33, -33, -33, -33, -33, -33, 0],
            "event_type": [
                _MESSAGE,
                _MESSAGE,
                _MESSAGE,
                "favorite",
                _MESSAGE,
                "view",
                "view",
            ],
            "ts": [-_WEEK - 1, -_WEEK, -_WEEK, -1, 0, 1, 0],
        },
        schema_overrides={
            "item_id": pl.Int32,
            "user_id": pl.Int32,
            "event_type": pl.Enum(["view", "favorite", _MESSAGE]),
        },
    )


@pytest.mark.parametrize("prepared", [False, True])
def test_popularity_for_candidate_rows(
    interactions: pl.DataFrame, *, prepared: bool
) -> None:
    """Candidate lookups agree with T-001, even at times without events."""
    history = interactions.lazy()
    candidates = pl.DataFrame(
        {
            "item_id": pl.Series([-33, 0, 42], dtype=pl.Int32),
            "request_id": ["x", "x", "x"],
        }
    )
    index = build_popularity_index(history).collect().lazy()
    model = PopularityRecommender(lookback_days=7).fit(
        TrainingSnapshot(history.limit(0), candidates)
    )
    if prepared:
        model.prepare_history(history)
    for ts, expected in ((-2, [3, 0, 0]), (0, [2, 0, 0]), (1, [1, 0, 0])):
        rows = candidates.with_columns(anchor_view_offset_us=pl.lit(ts, dtype=pl.Int64))
        actual = add_popularity(
            rows.lazy(), index, as_of_col="anchor_view_offset_us", lookback_days=7
        ).collect()
        assert_frame_equal(actual.drop("popularity_7d"), rows)
        scores = model.predict(
            PredictionBatch(rows.reverse(), history.filter(pl.col("ts") < ts))
        )
        assert actual["popularity_7d"].to_list() == expected
        assert scores.to_list() == expected[::-1]


@pytest.mark.parametrize("empty", [False, True])
def test_write_interaction_popularity(
    tmp_path: Path, interactions: pl.DataFrame, *, empty: bool
) -> None:
    """Export every input key and the exact count, including for an empty input."""
    output = tmp_path / "processed" / "interaction_popularity.parquet"
    expected = interactions.with_columns(
        popularity_7d=pl.Series([0, 1, 1, 3, 2, 1, 0], dtype=pl.Int64)
    )
    if empty:
        interactions = interactions.clear()
        expected = expected.clear()

    write_interaction_popularity(interactions.lazy(), output)

    order = ["item_id", "ts", "user_id", "event_type"]
    assert_frame_equal(pl.read_parquet(output).sort(order), expected.sort(order))
    assert list(output.parent.iterdir()) == [output]
