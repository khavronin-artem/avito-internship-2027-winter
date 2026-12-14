"""Rank items by point-in-time Jaccard similarity over their users."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Iterator
from heapq import nsmallest
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar, Self, cast, override

import polars as pl

from i2i_rec.models import (
    BaseRecommender,
    CatalogKey,
    PredictionBatch,
    TrainingSnapshot,
)

# Consecutive ranges let catalog-ordered requests reuse one partition at a time.
_BUCKET_WIDTH = 1 << 24

type Postings = dict[int, tuple[list[int], list[int]]]
_EMPTY_POSTINGS: tuple[list[int], list[int]] = ([], [])


def _jaccard(shared: int, anchor_count: int, item_count: int) -> float:
    return shared / (anchor_count + item_count - shared)


def _top_items(scores: dict[int, float], ids: list[int], limit: int) -> list[int]:
    best = nsmallest(limit, scores, key=lambda item: (-scores[item], item))
    zeros = (item for item in ids if item not in scores)
    return [*best, *islice(zeros, limit - len(best))]


def _postings(pairs: pl.DataFrame, key: str, value: str) -> Postings:
    grouped = pairs.group_by(key).agg("ts", value)
    return {
        ident: (times, ids)
        for ident, times, ids in cast(
            "Iterator[tuple[int, list[int], list[int]]]", grouped.iter_rows()
        )
    }


def _first_pairs(history: pl.LazyFrame) -> pl.DataFrame:
    """Reduce interactions to first occurrences.

    Returns:
        Distinct user–item pairs sorted by their first-event timestamp.
    """
    return (
        history.group_by("user_id", "item_id")
        .agg(pl.col("ts").min())
        .sort("ts")
        .collect(engine="streaming")
    )


class _HistoryIndex:
    """Sparse binary user × item matrix as time-ordered row and column postings."""

    def __init__(self, history: pl.LazyFrame) -> None:
        pairs = _first_pairs(history)
        self.by_item = _postings(pairs, "item_id", "user_id")
        self.by_user = _postings(pairs, "user_id", "item_id")

    def scores(
        self,
        anchor: int,
        ts: int,
        eligible: set[int],
        similarity: Callable[[int, int, int], float],
    ) -> dict[int, float]:
        """Score overlapping columns using only entries present before ``ts``.

        Returns:
            Similarity by eligible item ID for items with shared users.
        """
        anchor_count, shared = self.shared_counts(anchor, ts)
        return {
            item: similarity(count, anchor_count, self.item_count(item, ts))
            for item, count in shared.items()
            if item in eligible
        }

    def shared_counts(self, anchor: int, ts: int) -> tuple[int, Counter[int]]:
        """Return pre-anchor user counts for the anchor and its overlaps."""
        times, users = self.by_item.get(anchor, _EMPTY_POSTINGS)
        anchor_count = bisect_left(times, ts)
        shared: Counter[int] = Counter()
        for user in users[:anchor_count]:
            times, items = self.by_user[user]
            shared.update(items[: bisect_left(times, ts)])
        return anchor_count, shared

    def item_count(self, item: int, ts: int) -> int:
        """Return the number of users who interacted with an item before ``ts``."""
        return bisect_left(self.by_item.get(item, _EMPTY_POSTINGS)[0], ts)


class CovisitationRecommender(BaseRecommender):
    """Score Jaccard over distinct user sets strictly before the request anchor."""

    catalog_order_requests: ClassVar[bool] = True

    def __init__(self) -> None:
        """Initialize an unfitted index."""
        self._catalog: pl.DataFrame | None = None
        self._partitions: TemporaryDirectory[str] | None = None
        self._bucket: int | None = None
        self._index: _HistoryIndex | None = None
        self._key: CatalogKey | None = None
        self._ids: list[int] = []
        self._eligible: set[int] = set()

    _similarity = staticmethod(_jaccard)

    @override
    def fit(self, x: TrainingSnapshot, y: pl.Series | None = None) -> Self:
        """Set the active catalog and discard the previous history.

        Returns:
            This fitted estimator.
        """
        self._catalog = x.items.select("item_id", "microcat_id")
        self._partitions = None
        self._bucket = self._index = self._key = None
        self._ids = []
        self._eligible = set()
        return self

    @override
    def prepare_history(self, history: pl.LazyFrame) -> None:
        """Partition active-item history in one streaming pass."""
        if self._catalog is None:
            return
        partitions = TemporaryDirectory(prefix="covisitation-")
        catalog = self._catalog.lazy().select(
            "item_id", bucket=pl.col("microcat_id") // _BUCKET_WIDTH
        )
        _ = (
            history.select("user_id", "item_id", "ts")
            .join(catalog, on="item_id", how="inner")
            .sink_parquet(
                pl.PartitionBy(partitions.name, key="bucket", include_key=False),
                mkdir=True,
                maintain_order=False,
            )
        )
        self._partitions = partitions
        self._bucket = self._index = None

    def _history_for(self, microcat: int) -> _HistoryIndex | None:
        if self._partitions is None:
            return None
        bucket = microcat // _BUCKET_WIDTH
        if bucket != self._bucket:
            self._index = None
            path = Path(self._partitions.name) / f"bucket={bucket}"
            if path.is_dir():
                self._index = _HistoryIndex(pl.scan_parquet(path / "*.parquet"))
            self._bucket = bucket
        return self._index

    @override
    def predict(self, x: PredictionBatch) -> pl.Series:
        """Return exact similarity scores in candidate row order."""
        if x.candidates.is_empty():
            return pl.Series("score", [], dtype=pl.Float64)
        anchor = cast(int, x.candidates["anchor_item_id"][0])
        ts = cast(int, x.candidates["anchor_view_offset_us"][0])
        ids = cast("list[int]", x.candidates["item_id"].to_list())
        if self._partitions is not None and "microcat_id" in x.candidates.columns:
            index = self._history_for(cast(int, x.candidates["microcat_id"][0]))
        else:
            index = _HistoryIndex(x.history)
        scores = (
            index.scores(anchor, ts, set(ids), self._similarity)
            if index is not None
            else {}
        )
        return pl.Series("score", [scores.get(item, 0.0) for item in ids])

    @override
    def shortlist_for_anchor(
        self,
        key: CatalogKey,
        shard: pl.DataFrame,
        anchor_item_id: int,
        anchor_us: int,
        limit: int,
        /,
    ) -> list[int] | None:
        """Return exact top items from the entire shard, before shared exclusions."""
        if self._partitions is None:
            return None
        if key != self._key:
            self._ids = cast("list[int]", shard["item_id"].sort().to_list())
            self._eligible = set(self._ids)
            self._key = key
        index = self._history_for(key[0])
        scores = (
            index.scores(anchor_item_id, anchor_us, self._eligible, self._similarity)
            if index is not None
            else {}
        )
        return _top_items(scores, self._ids, limit)
