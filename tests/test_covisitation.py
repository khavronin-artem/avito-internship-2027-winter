"""Check point-in-time co-visitation scores and shared checker ranking."""

from pathlib import Path

import polars as pl
import pytest

from i2i_rec.covisitation import CovisitationRecommender
from i2i_rec.models import PredictionBatch, TrainingSnapshot
from i2i_rec.pipelines.rank import rank_items
from i2i_rec.popularity import PopularityRecommender
from i2i_rec.validation.harness import write_answers

_ANCHOR_TS = -10


@pytest.fixture
def inputs() -> tuple[pl.DataFrame, pl.LazyFrame]:
    """Return a catalog and events for an anchor with two related candidates."""
    rows = [
        (1, 10, -20, "view"),
        (2, 10, -20, "view"),
        (1, 10, -19, "favorite"),
        (1, 11, -18, "first_text_message"),
        (1, 11, -17, "view"),
        (3, 11, -18, "first_text_message"),
        (4, 11, -18, "first_text_message"),
        (5, 11, -18, "first_text_message"),
        (2, 12, -18, "first_text_message"),
        (1, 14, -18, "view"),  # Related, but in another region.
        (21, 15, -18, "first_text_message"),
        (22, 15, -18, "first_text_message"),
        (8, 10, _ANCHOR_TS, "view"),
        (2, 11, _ANCHOR_TS, "view"),
        (6, 12, _ANCHOR_TS, "view"),
        (9, 10, _ANCHOR_TS + 1, "view"),
        (9, 11, _ANCHOR_TS + 1, "view"),
        (7, 12, _ANCHOR_TS + 1, "view"),
        (1, 13, _ANCHOR_TS + 1, "view"),
    ]
    items = pl.DataFrame(
        {
            "item_id": pl.Series([14, 13, 11, 12, 10, 15], dtype=pl.Int32),
            "microcat_id": [1] * 6,
            "region_id": [1, None, None, None, None, None],
        }
    )
    history = pl.DataFrame(
        rows,
        schema=["user_id", "item_id", "ts", "event_type"],
        schema_overrides={"user_id": pl.Int32, "item_id": pl.Int32},
        orient="row",
    ).lazy()
    return items, history


@pytest.mark.parametrize("prepared", [False, True])
def test_jaccard(inputs: tuple[pl.DataFrame, pl.LazyFrame], *, prepared: bool) -> None:
    """Deduplicate users and compute both marginals at each request boundary."""
    items, history = inputs
    snapshot = TrainingSnapshot(history.limit(0), items)
    model = CovisitationRecommender().fit(snapshot)
    if prepared:
        model.prepare_history(history)
    shard = items.filter(pl.col("region_id").is_null())
    candidates = shard.filter(pl.col("item_id") != 10).with_columns(
        anchor_item_id=pl.lit(10)
    )
    popularity = PopularityRecommender(lookback_days=7).fit(snapshot)
    # Score times out of order so the prepared index cannot depend on time monotonicity.
    for ts, scores, ranking in (
        (_ANCHOR_TS + 2, [1 / 4, 3 / 7, 1 / 6, 0], [11, 13, 12, 15]),
        (_ANCHOR_TS, [0, 1 / 5, 1 / 2, 0], [12, 11, 13, 15]),
        (_ANCHOR_TS + 1, [0, 2 / 6, 1 / 4, 0], [11, 12, 13, 15]),
    ):
        batch = PredictionBatch(
            candidates.with_columns(anchor_view_offset_us=pl.lit(ts)),
            history.filter(pl.col("ts") < ts),
        )
        actual = model.predict(batch)
        assert actual.to_list() == pytest.approx(scores)
        assert rank_items(candidates, actual, 4) == ranking
        assert rank_items(candidates, popularity.predict(batch), 4) == [11, 15, 12, 13]
    if prepared:
        popularity.prepare_history(history)
        assert popularity.shortlist((1, None), shard, _ANCHOR_TS, 2) == [11, 15]
        shortlist = model.shortlist_for_anchor((1, None), shard, 10, _ANCHOR_TS, 2)
        assert shortlist == [10, 12]


def test_checker_exports(
    inputs: tuple[pl.DataFrame, pl.LazyFrame], tmp_path: Path
) -> None:
    """Share anchor/contact exclusions, zero backfill, and checker row order."""
    items, history = inputs
    requests = pl.DataFrame(
        {
            "request_id": ["other-region", "unfiltered", "contacted", "cold-anchor"],
            "user_id": [99, 99, 2, 99],
            "anchor_item_id": pl.Series([14, 10, 10, 13], dtype=pl.Int32),
            "anchor_view_offset_us": [_ANCHOR_TS] * 4,
        }
    )
    main, extra = write_answers(
        CovisitationRecommender(),
        history,
        items.lazy(),
        (requests.lazy(), requests.reverse().lazy()),
        tmp_path,
    )
    expected = [
        "other-region,",
        "unfiltered,12 11 13 15",
        "contacted,11 13 15",
        "cold-anchor,10 11 12 15",
    ]
    for path, rows in ((main, expected), (extra, expected[::-1])):
        assert path.read_text(encoding="utf-8").splitlines() == [
            "request_id,item_ids",
            *rows,
        ]
