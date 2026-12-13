"""Check fixed-snapshot ALS retrieval through the checker export."""

from pathlib import Path

import polars as pl

from i2i_rec.als import ALSRecommender
from i2i_rec.validation.harness import write_answers
from i2i_rec.validation.split import TRAIN_GAP_US


def test_als_neighbors_and_cold_start(tmp_path: Path) -> None:
    """Train real factors and exclude other shards, contacts and late events."""
    cold_ids = list(range(100, 240))
    items = pl.DataFrame(
        {
            "item_id": [20, 10, 30, -3, -2, -1, *reversed(cold_ids)],
            "microcat_id": [1, 1, 1, 1, 1, 2, *([1] * len(cold_ids))],
            "region_id": [None, None, None, None, 2, None, *([None] * len(cold_ids))],
        }
    ).cast({"item_id": pl.Int32})
    start = -TRAIN_GAP_US
    rows = [
        (user, item, start - 1, "view")
        for user, user_items in ((1, (10, 20, -2, -1)), (2, (30,)), (3, (30,)))
        for item in user_items
    ]
    rows.extend(
        [
            (1, -3, start, "view"),
            (1, -3, start + 1, "view"),
            (9, 20, start + 1, "first_text_message"),
        ]
    )
    history = pl.DataFrame(
        rows,
        schema=["user_id", "item_id", "ts", "event_type"],
        schema_overrides={"item_id": pl.Int32, "user_id": pl.Int32},
        orient="row",
    ).lazy()
    requests = pl.DataFrame(
        {
            "request_id": ["warm", "contacted", "cold"],
            "user_id": [8, 9, 8],
            "anchor_item_id": pl.Series([10, 10, -3], dtype=pl.Int32),
            "anchor_view_offset_us": [-1, -1, -1],
        }
    )
    main, extra = write_answers(
        ALSRecommender(factors=4, num_threads=1),
        history,
        items.lazy(),
        (requests.lazy(), requests.reverse().lazy()),
        tmp_path,
    )
    expected = [
        "warm,20 30 -3 100 101 102 103 104 105 106",
        "contacted,30 -3 100 101 102 103 104 105 106 107",
        "cold,10 20 30 100 101 102 103 104 105 106",
    ]
    for path, lines in ((main, expected), (extra, expected[::-1])):
        assert path.read_text(encoding="utf-8").splitlines() == [
            "request_id,item_ids",
            *lines,
        ]
