"""Rank items by the number of recent first messages."""

from __future__ import annotations

from array import array
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterator, Sequence
from heapq import heapify, heappop, heappush
from itertools import islice
from operator import itemgetter
from typing import ClassVar, Self, cast, override

import polars as pl

from i2i_rec.models import (
    BaseRecommender,
    CatalogKey,
    PredictionBatch,
    TrainingSnapshot,
)
from i2i_rec.popularity_features import (
    add_popularity,
    build_popularity_index,
    lookback_us,
)


class _RollingShard:
    """Track positive counts as messages enter and leave the lookback window."""

    def __init__(self, items: pl.Series, times: dict[int, Sequence[int]]) -> None:
        self.items = array("q", cast("list[int]", items.sort().to_list()))
        self.events = sorted(
            (ts, item) for item in self.items for ts in times.get(item, ())
        )
        self.start = self.end = 0
        self.counts: Counter[int] = Counter()
        self.heap: list[tuple[int, int]] = []

    def _advance(self, start_us: int, anchor_us: int) -> None:
        """Update counts from only the events that entered or left the window."""
        start = bisect_left(self.events, start_us, key=itemgetter(0))
        end = bisect_left(self.events, anchor_us, key=itemgetter(0))
        if start < self.start or end < self.end:
            self.counts.clear()
            self.heap.clear()
            self.start = self.end = start

        changes = Counter(item for _, item in self.events[max(start, self.end) : end])
        changes.subtract(
            item for _, item in self.events[self.start : min(start, self.end)]
        )
        for item, change in changes.items():
            if change == 0:
                continue
            count = self.counts[item] + change
            if count > 0:
                self.counts[item] = count
                heappush(self.heap, (-count, item))
            else:
                del self.counts[item]
        self.start, self.end = start, end

    def top(self, start_us: int, anchor_us: int, limit: int) -> list[int]:
        """Return the highest-scoring items with item-ID tie-breaking."""
        self._advance(start_us, anchor_us)
        # Obsolete entries are discarded lazily; compact to bound their memory.
        if len(self.heap) > 2 * len(self.counts) + limit:
            self.heap = [(-count, item) for item, count in self.counts.items()]
            heapify(self.heap)

        best: dict[int, int] = {}
        while len(self.heap) > 0 and len(best) < min(limit, len(self.counts)):
            score, item = heappop(self.heap)
            if -score == self.counts[item]:
                best[item] = score
        for item, score in best.items():
            heappush(self.heap, (score, item))
        zeros = (item for item in self.items if item not in self.counts)
        return [*best, *islice(zeros, limit - len(best))]


def _message_times(index: pl.DataFrame) -> dict[int, Sequence[int]]:
    """Expand the shared index into the events needed by the rolling shortlist.

    Returns:
        Timestamps per item, with one entry per message.
    """
    times = index.group_by("item_id").agg(
        pl.col("message_ts").repeat_by("message_count").explode()
    )
    return dict(cast("Iterator[tuple[int, Sequence[int]]]", times.iter_rows()))


class PopularityRecommender(BaseRecommender):
    """Count first messages in each request's lookback window."""

    chronological_requests: ClassVar[bool] = True

    def __init__(self, lookback_days: int) -> None:
        """Set the lookback in whole days."""
        self.lookback_days = lookback_days
        self._index: pl.DataFrame | None = None
        self._times: dict[int, Sequence[int]] | None = None
        self._shards: dict[CatalogKey, _RollingShard] = {}

    @override
    def fit(self, x: TrainingSnapshot, y: pl.Series | None = None) -> Self:
        """Clear the index so it cannot carry over to a new snapshot.

        Returns:
            This fitted estimator.
        """
        _ = lookback_us(self.lookback_days)
        self._index = None
        self._times = None
        self._shards.clear()
        return self

    @override
    def prepare_history(self, history: pl.LazyFrame) -> None:
        """Index the history once instead of scanning it per request."""
        self._index = build_popularity_index(history).collect(engine="streaming")
        self._times = _message_times(self._index)
        self._shards.clear()

    @override
    def shortlist(
        self, key: CatalogKey, shard: pl.DataFrame, anchor_us: int, limit: int, /
    ) -> list[int] | None:
        """Rank one shard directly from its rolling message counts.

        Returns:
            The ordered shortlist, or None if history has not been prepared.
        """
        if self._times is None:
            return None
        if key not in self._shards:
            self._shards[key] = _RollingShard(shard["item_id"], self._times)
        return self._shards[key].top(
            anchor_us - lookback_us(self.lookback_days), anchor_us, limit
        )

    @override
    def predict(self, x: PredictionBatch) -> pl.Series:
        """Count messages in ``[anchor - lookback, anchor)``.

        Returns:
            A score for each candidate, in input order.
        """
        if x.candidates.is_empty():
            return pl.Series("score", [], dtype=pl.Int64)
        index = (
            build_popularity_index(x.history)
            if self._index is None
            else self._index.lazy()
        )
        rows = (
            x.candidates.lazy()
            .select(
                pl.col("item_id").cast(pl.Int64),
                pl.col("anchor_view_offset_us").cast(pl.Int64),
            )
            .with_row_index("_candidate_order")
        )
        scores = add_popularity(
            rows,
            index.with_columns(pl.col("item_id").cast(pl.Int64)),
            as_of_col="anchor_view_offset_us",
            lookback_days=self.lookback_days,
        ).sort("_candidate_order")
        return (
            scores.select(f"popularity_{self.lookback_days}d")
            .collect()
            .to_series()
            .alias("score")
        )
