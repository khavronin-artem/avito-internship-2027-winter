"""Verify the history blend and deterministic parallel request scoring."""

import csv
from pathlib import Path

import polars as pl
import pytest

from i2i_rec.covisitation import CovisitationRecommender
from i2i_rec.models import PredictionBatch, TrainingSnapshot
from i2i_rec.personalized import PersonalizedRecommender
from i2i_rec.validation.harness import run_validation, write_answers
from i2i_rec.validation.split import Split


@pytest.fixture
def inputs() -> tuple[pl.DataFrame, pl.LazyFrame, pl.DataFrame]:
    """Return two shards and anchors on either side of a history event."""
    items = pl.DataFrame(
        {
            "item_id": [10, 11, 12, 13, 14, 15, 20, 21],
            "microcat_id": [1] * 8,
            "region_id": [None] * 6 + [2, 2],
        },
        schema_overrides={"item_id": pl.Int32},
    )
    history = pl.DataFrame(
        [
            (2, 10, -100, "view"),
            (4, 10, -100, "view"),
            (5, 10, -100, "view"),
            (2, 12, -90, "view"),
            (1, 11, -30, "first_text_message"),
            (1, 11, -25, "view"),
            (3, 11, -100, "view"),
            (3, 13, -100, "view"),
            (1, 14, -10, "view"),
            (1, 10, -10, "view"),
            (1, 15, -7, "view"),
            (3, 15, -7, "view"),
            (1, 20, -20, "view"),
            (1, 21, -20, "view"),
        ],
        schema=["user_id", "item_id", "ts", "event_type"],
        schema_overrides={"user_id": pl.Int32, "item_id": pl.Int32},
        orient="row",
    ).lazy()
    requests = pl.DataFrame(
        {
            "request_id": ["later", "other-shard", "earlier", "unknown"],
            "user_id": [1, 1, 1, 99],
            "anchor_item_id": [10, 20, 10, 99],
            "anchor_view_offset_us": [-8, -10, -10, -10],
        },
        schema_overrides={"user_id": pl.Int32, "anchor_item_id": pl.Int32},
    )
    return items, history, requests


def test_point_in_time_blend(
    inputs: tuple[pl.DataFrame, pl.LazyFrame, pl.DataFrame],
) -> None:
    """Use earlier distinct seeds and retain the anchor-only fallback."""
    items, history, _ = inputs
    snapshot = TrainingSnapshot(history.limit(0), items)
    model = PersonalizedRecommender().fit(snapshot)
    anchor_only = PersonalizedRecommender(history_weight=0).fit(snapshot)
    baseline = CovisitationRecommender().fit(snapshot)
    candidates = items.filter(pl.col("item_id").is_in([12, 13, 14, 15])).with_columns(
        user_id=pl.lit(1), anchor_item_id=pl.lit(10), anchor_view_offset_us=pl.lit(-10)
    )
    batch = PredictionBatch(candidates, history)
    assert model.predict(batch).to_list() == pytest.approx([1 / 6, 1 / 4, 0, 0])
    anchor_scores = baseline.predict(PredictionBatch(candidates, history)).to_list()
    assert anchor_only.predict(batch).to_list() == anchor_scores
    no_history = PredictionBatch(candidates.with_columns(user_id=pl.lit(99)), history)
    assert model.predict(no_history).to_list() == anchor_scores


def test_parallel_validation_and_exports(
    inputs: tuple[pl.DataFrame, pl.LazyFrame, pl.DataFrame], tmp_path: Path
) -> None:
    """Reuse the same ranking in validation and both ordered exports."""
    items, history, requests = inputs
    labeled = requests.drop("request_id").join(
        items.rename({"item_id": "anchor_item_id"}), on="anchor_item_id", how="inner"
    )
    split = Split(
        0,
        history.limit(0),
        labeled,
        {(1, 1, None): {13}, (1, 1, 2): {21}},
        {1: {11}},
        history,
        items.lazy(),
    )
    serial = PersonalizedRecommender(workers=1)
    parallel = PersonalizedRecommender(workers=2)
    assert run_validation(serial, split) == run_validation(parallel, split)
    frames = (requests.lazy(), requests.reverse().lazy())
    serial_answers = write_answers(
        serial, history, items.lazy(), frames, tmp_path / "serial"
    )
    parallel_answers = write_answers(
        parallel, history, items.lazy(), frames, tmp_path / "parallel"
    )
    for one, two in zip(serial_answers, parallel_answers, strict=True):
        assert one.read_bytes() == two.read_bytes()
    with parallel_answers[0].open(newline="", encoding="utf-8") as source:
        assert list(csv.reader(source)) == [
            ["request_id", "item_ids"],
            ["later", "14 12 13 15"],
            ["other-shard", "21"],
            ["earlier", "13 12 14 15"],
            ["unknown", ""],
        ]
