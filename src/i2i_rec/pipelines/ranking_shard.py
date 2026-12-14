"""Build bounded point-in-time ranking features for one catalog shard."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from heapq import nsmallest
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl
from numpy.typing import NDArray

from i2i_rec.covisitation import _first_pairs, _top_items
from i2i_rec.itemknn import _cosine
from i2i_rec.models import CatalogKey, ShortlistRequest
from i2i_rec.personalized import _history_seeds, _recent_history
from i2i_rec.pipelines.rank import excluded_items
from i2i_rec.popularity import _message_times, _RollingShard
from i2i_rec.popularity_features import build_popularity_index
from i2i_rec.validation.metrics import ndcg_at_k, recall_at_k
from i2i_rec.validation.split import DAY_US

LIMIT = 100
_DIAGNOSTIC_DEPTHS = (LIMIT, 200, 500)
_CHUNK = 256
_LOOKBACK = 7 * DAY_US
_UNORDERED_REQUESTS = "Shard requests must be ordered by timestamp"

FEATURE_SCHEMA = {
    "request_set": pl.String,
    "request_id": pl.String,
    "user_id": pl.Int32,
    "anchor_item_id": pl.Int32,
    "anchor_view_offset_us": pl.Int64,
    "microcat_id": pl.Int32,
    "region_id": pl.Int32,
    "candidate_item_id": pl.Int32,
    "retrieval_rank": pl.UInt16,
    "popularity_7d": pl.Int64,
    "covisitation_jaccard": pl.Float64,
    "itemknn_cosine": pl.Float64,
    "history_similarity": pl.Float64,
}

type RequestRow = tuple[str, str, int, int, int]
type FeatureRow = tuple[
    str, str, int, int, int, int, int | None, int, int, int, float, float, float | None
]
type Targets = dict[tuple[int, int, int | None], set[int]]


def _posting_offsets(codes: NDArray[np.intp]) -> NDArray[np.intp]:
    offsets = np.insert(np.bincount(codes), 0, 0)
    return offsets.cumsum(dtype=np.intp)  # pyrefly: ignore[partially-unknown-type]


class _ShardIndex:
    """Compact user–item postings with active prefixes at the current request."""

    def __init__(self, events: pl.LazyFrame, eligible: pl.Series) -> None:
        pairs = _first_pairs(events)
        self.times = pairs["ts"].to_numpy()
        users, self.user_codes = np.unique(
            pairs["user_id"].to_numpy(), return_inverse=True
        )
        self.items, self.item_codes = np.unique(
            pairs["item_id"].to_numpy(), return_inverse=True
        )
        self.item_columns = {
            item: column
            for column, item in enumerate(cast("list[int]", self.items.tolist()))
        }
        self.eligible = np.isin(self.items, eligible.to_numpy())
        self.user_offsets = _posting_offsets(self.user_codes)
        self.item_offsets = _posting_offsets(self.item_codes)
        # Stable grouping preserves first-event order inside each posting.
        self.by_user = self.item_codes[np.argsort(self.user_codes, stable=True)]
        self.by_item = self.user_codes[np.argsort(self.item_codes, stable=True)]
        self.user_counts = np.zeros(len(users), dtype=np.intp)  # pyrefly: ignore[partially-unknown-type]
        self.item_counts = np.zeros_like(self.item_offsets[:-1])  # pyrefly: ignore[partially-unknown-type]
        self.cursor = 0

    def advance(self, offset: int) -> None:
        """Activate first events strictly before the request timestamp.

        Raises:
            ValueError: If the request would rewind the active postings.
        """
        end = int(self.times.searchsorted(offset))
        if end < self.cursor:
            raise ValueError(_UNORDERED_REQUESTS)
        new = slice(self.cursor, end)
        np.add.at(self.user_counts, self.user_codes[new], 1)
        np.add.at(self.item_counts, self.item_codes[new], 1)
        self.cursor = end

    def overlap(self, item: int) -> tuple[int, NDArray[np.intp]]:
        """Find overlaps between an item and other active items.

        Returns:
            The item's active user count and shared counts by item column.
        """
        column = self.item_columns.get(item)
        if column is None:
            return 0, self.by_user[:0]
        start = int(cast("np.intp", self.item_offsets[column]))
        count = int(cast("np.intp", self.item_counts[column]))
        if count == 0:
            return 0, self.by_user[:0]
        users = self.by_item[start : start + count]
        lengths = self.user_counts[users]
        ends = lengths.cumsum(dtype=np.intp)  # pyrefly: ignore[partially-unknown-type]
        # Expand the active user slices into indexes in the flat posting array.
        bases = self.user_offsets[users] - (ends - lengths)
        positions = np.repeat(bases, lengths)
        positions += np.arange(int(cast("np.intp", ends[-1])))  # pyrefly: ignore[partially-unknown-type]
        return count, np.bincount(self.by_user[positions])

    def jaccard(
        self, count: int, shared: NDArray[np.intp]
    ) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        """Score eligible overlaps with the current user counts.

        Returns:
            Parallel arrays of candidate columns and Jaccard scores.
        """
        columns = np.flatnonzero(shared)
        columns = columns[self.eligible[columns]]
        overlap = shared[columns]
        return columns, overlap / (count + self.item_counts[columns] - overlap)

    def scores(
        self, columns: NDArray[np.intp], values: NDArray[np.float64]
    ) -> dict[int, float]:
        """Convert scores to item-ID keys.

        Returns:
            Scores indexed by the original item IDs for the top-k routines.
        """
        ids = cast("list[int]", self.items[columns].tolist())
        return dict(zip(ids, cast("list[float]", values.tolist()), strict=True))

    def cosine(self, item: int, anchor_count: int, shared: NDArray[np.intp]) -> float:
        """Return ItemKNN cosine for an eligible overlap."""
        column = self.item_columns[item]
        return _cosine(
            int(cast("np.intp", shared[column])),
            anchor_count,
            int(cast("np.intp", self.item_counts[column])),
        )


@dataclass(frozen=True)
class ShardJob:
    """All inputs for one independent, chronologically ordered shard."""

    key: CatalogKey
    history: Path
    output: Path
    ids: pl.Series
    requests: list[RequestRow]
    contacts: dict[int, set[int]]
    labels: Targets
    history_weight: float


@dataclass(frozen=True)
class ShardResult:
    """Feature chunks and additive diagnostics for evaluated requests."""

    paths: list[Path]
    evaluated: int
    totals: dict[str, float]


@dataclass
class _ShardFeatures:
    index: _ShardIndex
    recent: dict[int, tuple[list[int], list[int]]]
    messages: dict[int, Sequence[int]]
    popularity: _RollingShard
    ids: list[int]

    def rows(
        self, job: ShardJob, row: RequestRow, totals: dict[str, float]
    ) -> tuple[list[FeatureRow], bool]:
        name, request_id, user, anchor, offset = row
        excluded = excluded_items(anchor, job.contacts.get(user, set()))
        self.index.advance(offset)
        anchor_count, shared, jaccard, history = _similarities(
            self.index,
            self.recent,
            ShortlistRequest(job.key, user, anchor, offset, LIMIT),
        )
        scores = _blend(jaccard, history, job.history_weight)
        relevant = job.labels.get((user, *job.key), set()) - {anchor}
        evaluate = len(relevant) > 0
        ranking = _shortlist(
            scores,
            excluded,
            self.popularity,
            offset,
            _DIAGNOSTIC_DEPTHS[-1] if evaluate else LIMIT,
        )
        if evaluate:
            baseline = _top_items(scores, self.ids, LIMIT + len(excluded))
            baseline = [item for item in baseline if item not in excluded][:LIMIT]
            _diagnose(totals, ranking, baseline, relevant)
        return [
            (
                name,
                request_id,
                user,
                anchor,
                offset,
                *job.key,
                item,
                rank,
                _count(self.messages.get(item, ()), offset),
                jaccard.get(item, 0.0),
                self.index.cosine(item, anchor_count, shared)
                if item in jaccard
                else 0.0,
                history.get(item, 0.0) if history is not None else None,
            )
            for rank, item in enumerate(ranking[:LIMIT], 1)
        ], evaluate


def _shortlist(
    scores: dict[int, float],
    excluded: set[int],
    popularity: _RollingShard,
    offset: int,
    limit: int,
) -> list[int]:
    chosen = nsmallest(
        limit,
        (item for item in scores if item not in excluded),
        key=lambda item: (-scores[item], item),
    )
    slots = limit - len(chosen)
    if slots > 0:
        unavailable = excluded.union(chosen)
        popular = popularity.top(offset - _LOOKBACK, offset, slots + len(unavailable))
        chosen.extend(item for item in popular if item not in unavailable)
    return chosen[:limit]


def _diagnose(
    totals: dict[str, float],
    ranking: list[int],
    baseline: list[int],
    relevant: set[int],
) -> None:
    totals["ndcg_at_10"] += ndcg_at_k(ranking, relevant)
    totals["id_backfill_ndcg_at_10"] += ndcg_at_k(baseline, relevant)
    totals["id_backfill_recall_at_100"] += recall_at_k(baseline, relevant, LIMIT)
    totals["id_backfill_oracle_ndcg_at_10"] += ndcg_at_k(
        tuple(relevant.intersection(baseline)), relevant
    )
    for depth in _DIAGNOSTIC_DEPTHS:
        retrieved = relevant.intersection(ranking[:depth])
        totals[f"candidate_recall_at_{depth}"] += len(retrieved) / len(relevant)
        totals[f"oracle_ndcg_at_10_from_{depth}"] += ndcg_at_k(
            tuple(retrieved), relevant
        )


def _similarities(
    index: _ShardIndex,
    recent: dict[int, tuple[list[int], list[int]]],
    request: ShortlistRequest,
) -> tuple[int, NDArray[np.intp], dict[int, float], dict[int, float] | None]:
    anchor_count, shared = index.overlap(request.anchor)
    anchor_scores = index.scores(*index.jaccard(anchor_count, shared))
    seeds = _history_seeds(recent, request)
    if len(seeds) == 0:
        return anchor_count, shared, anchor_scores, None
    history = np.zeros(len(index.items), dtype=np.float64)  # pyrefly: ignore[partially-unknown-type]
    for seed in seeds:
        columns, scores = index.jaccard(*index.overlap(seed))
        history[columns] += scores / len(seeds)
    columns = np.flatnonzero(history)
    return anchor_count, shared, anchor_scores, index.scores(columns, history[columns])


def _blend(
    anchor: dict[int, float], history: dict[int, float] | None, weight: float
) -> dict[int, float]:
    if history is None or weight == 0:
        return anchor
    if weight == 1:
        return history
    scores = {item: (1 - weight) * score for item, score in anchor.items()}
    for item, score in history.items():
        scores[item] = scores.get(item, 0.0) + weight * score
    return scores


def _count(times: Sequence[int], offset: int) -> int:
    return bisect_left(times, offset) - bisect_left(times, offset - _LOOKBACK)


def build_shard(job: ShardJob) -> ShardResult:
    """Select eligible candidates and materialize bounded chunks of raw features.

    Returns:
        Temporary feature paths and additive retrieval diagnostics.
    """
    events = (
        pl.scan_parquet(job.history / "*.parquet")
        if job.history.is_dir()
        else pl.LazyFrame(
            schema={
                "item_id": pl.Int32,
                "user_id": pl.Int32,
                "ts": pl.Int64,
                "event_type": pl.String,
            }
        )
    )
    index = _ShardIndex(events, job.ids)
    recent = _recent_history(events, {row[2] for row in job.requests})
    messages = _message_times(
        build_popularity_index(events).collect(engine="streaming")
    )
    popularity = _RollingShard(job.ids, messages)
    ids: list[int] = list(popularity.items)
    scorer = _ShardFeatures(index, recent, messages, popularity, ids)
    totals: defaultdict[str, float] = defaultdict(float)
    evaluated = 0
    paths: list[Path] = []
    job.output.mkdir()
    for start in range(0, len(job.requests), _CHUNK):
        rows: list[FeatureRow] = []
        for row in job.requests[start : start + _CHUNK]:
            features, counted = scorer.rows(job, row, totals)
            rows.extend(features)
            evaluated += counted
        if len(rows) > 0:
            path = job.output / f"{start:08d}.parquet"
            pl.DataFrame(rows, schema=FEATURE_SCHEMA, orient="row").write_parquet(path)
            paths.append(path)
    return ShardResult(paths, evaluated, dict(totals))
