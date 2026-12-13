"""Blend point-in-time co-visitation with a user's recent items."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar, Self, cast, override

import polars as pl

from i2i_rec.covisitation import (
    _EMPTY_POSTINGS,
    Postings,
    _HistoryIndex,
    _jaccard,
    _postings,
    _top_items,
)
from i2i_rec.models import (
    BaseRecommender,
    CatalogKey,
    PredictionBatch,
    ShortlistRequest,
    TrainingSnapshot,
)

_SHARD = ("microcat_id", "region_id")
_HISTORY_DEPTH = 10
_INVALID_WEIGHT = "History weight must be between 0 and 1."
_INVALID_WORKERS = "Worker count must be positive."
_NOT_PREPARED = "Prepare history before scoring request batches."


def _recent_history(events: pl.LazyFrame, users: set[int]) -> Postings:
    return _postings(
        events.filter(
            pl.col("user_id").is_in(pl.Series(list(users), dtype=pl.Int32).implode()),
            pl.col("event_type").is_in(["view", "first_text_message"]),
        )
        .select("user_id", "ts", "item_id")
        .sort("ts", "item_id", descending=[False, True])
        .collect(engine="streaming"),
        "user_id",
        "item_id",
    )


def _scores(
    index: _HistoryIndex,
    recent: Postings,
    eligible: set[int],
    request: ShortlistRequest,
    weight: float,
) -> dict[int, float]:
    scores = index.scores(request.anchor, request.offset, eligible, _jaccard)
    if weight == 0:
        return scores
    seeds = _history_seeds(recent, request)
    if len(seeds) == 0:
        return scores

    blended = (
        {item: (1 - weight) * score for item, score in scores.items()}
        if weight < 1
        else {}
    )
    per_item = weight / len(seeds)
    for seed in seeds:
        for item, score in index.scores(
            seed, request.offset, eligible, _jaccard
        ).items():
            blended[item] = blended.get(item, 0.0) + per_item * score
    return blended


def _history_seeds(recent: Postings, request: ShortlistRequest) -> dict[int, None]:
    times, items = recent.get(request.user, _EMPTY_POSTINGS)
    seeds: dict[int, None] = {}
    for position in range(bisect_left(times, request.offset) - 1, -1, -1):
        item = items[position]
        if item != request.anchor:
            seeds[item] = None
            if len(seeds) == _HISTORY_DEPTH:
                break
    return seeds


def partition_history(
    history: pl.LazyFrame, catalog: pl.DataFrame, requests: pl.DataFrame, path: Path
) -> dict[CatalogKey, int]:
    """Write the active history for requested catalog shards in one pass.

    Returns:
        Mapping from catalog keys to the written partition IDs.
    """
    shards = requests.select(*_SHARD).drop_nulls("microcat_id").unique()
    shards = shards.with_row_index("shard_id").select(*_SHARD, "shard_id")
    items = catalog.lazy().join(shards.lazy(), on=_SHARD, nulls_equal=True)
    history.select("user_id", "item_id", "ts", "event_type").join(
        items.select("item_id", "shard_id"), on="item_id"
    ).sink_parquet(
        pl.PartitionBy(path, key="shard_id", include_key=False),
        mkdir=True,
        maintain_order=False,
    )
    rows = cast("Iterator[tuple[int, int | None, int]]", shards.iter_rows())
    return {(microcat, region): shard_id for microcat, region, shard_id in rows}


@dataclass(frozen=True)
class _ShardBatch:
    path: Path
    ids: list[int]
    requests: list[tuple[int, ShortlistRequest]]
    weight: float


def _rank_shard(batch: _ShardBatch) -> list[tuple[int, list[int]]]:
    if not batch.path.is_dir():
        return [(row, batch.ids[: request.limit]) for row, request in batch.requests]
    events = pl.scan_parquet(batch.path / "*.parquet")
    index = _HistoryIndex(events)
    recent = (
        _recent_history(events, {request.user for _, request in batch.requests})
        if batch.weight > 0
        else {}
    )
    eligible = set(batch.ids)
    return [
        (
            row,
            _top_items(
                _scores(index, recent, eligible, request, batch.weight),
                batch.ids,
                request.limit,
            ),
        )
        for row, request in batch.requests
    ]


class PersonalizedRecommender(BaseRecommender):
    """Rerank the active shard with exact anchor and recent-history Jaccard."""

    batch_shortlists: ClassVar[bool] = True

    def __init__(self, *, history_weight: float = 0.5, workers: int = 4) -> None:
        """Set the history weight and maximum number of independent shard workers.

        Raises:
            ValueError: If the weight or worker count is outside its supported range.
        """
        if not 0 <= history_weight <= 1:
            raise ValueError(_INVALID_WEIGHT)
        if workers < 1:
            raise ValueError(_INVALID_WORKERS)
        self.history_weight = history_weight
        self.workers = workers
        self._catalog = pl.DataFrame()
        self._partitions: TemporaryDirectory[str] | None = None
        self._shard_ids: dict[CatalogKey, int] = {}

    @override
    def fit(self, x: TrainingSnapshot, y: pl.Series | None = None) -> Self:
        """Store the active catalog and discard any prior history partition.

        Returns:
            This fitted estimator.
        """
        self._catalog = x.items.select("item_id", *_SHARD)
        self._partitions = None
        self._shard_ids = {}
        return self

    @override
    def prepare_requests(
        self, history: pl.LazyFrame, requests: pl.DataFrame, /
    ) -> None:
        """Partition active-item history by requested shard for independent workers."""
        partitions = TemporaryDirectory(prefix="personalized-")
        self._shard_ids = partition_history(
            history, self._catalog, requests, Path(partitions.name)
        )
        self._partitions = partitions

    @override
    def shortlist_requests(
        self,
        requests: Sequence[ShortlistRequest],
        pools: dict[CatalogKey, pl.DataFrame],
        /,
    ) -> list[list[int]]:
        """Score independent shard batches and restore request order.

        Returns:
            One pre-exclusion shortlist per request, in input order.

        Raises:
            RuntimeError: If history has not been prepared.
        """
        if self._partitions is None:
            raise RuntimeError(_NOT_PREPARED)
        grouped: dict[CatalogKey, list[tuple[int, ShortlistRequest]]] = defaultdict(
            list
        )
        for row, request in enumerate(requests):
            grouped[request.key].append((row, request))
        batches = [
            _ShardBatch(
                Path(self._partitions.name) / f"shard_id={self._shard_ids[key]}",
                cast("list[int]", pools[key]["item_id"].sort().to_list()),
                grouped[key],
                self.history_weight,
            )
            for key in sorted(grouped, key=lambda key: len(grouped[key]), reverse=True)
        ]
        rankings: list[list[int]] = [[] for _ in requests]
        if self.workers == 1 or len(batches) <= 1:
            for batch in batches:
                for row, ranking in _rank_shard(batch):
                    rankings[row] = ranking
        else:
            # Spawn workers because Polars can have running threads in the parent.
            with ProcessPoolExecutor(
                max_workers=min(self.workers, len(batches)),
                mp_context=get_context("spawn"),
            ) as executor:
                for scored in executor.map(_rank_shard, batches):
                    for row, ranking in scored:
                        rankings[row] = ranking
        return rankings

    @override
    def predict(self, x: PredictionBatch) -> pl.Series:
        """Score a single request in candidate-row order.

        Returns:
            Candidate scores with zero for items with no overlap.
        """
        candidates = x.candidates
        if candidates.is_empty():
            return pl.Series("score", [], dtype=pl.Float64)

        anchor = cast(int, candidates["anchor_item_id"][0])
        shard = self._catalog.filter(pl.col("item_id") == anchor).select(*_SHARD)
        if shard.is_empty():
            return pl.repeat(0.0, candidates.height, dtype=pl.Float64, eager=True)
        key = cast("CatalogKey", shard.row(0))
        events = x.history.join(
            self._catalog.lazy()
            .join(shard.lazy(), on=_SHARD, nulls_equal=True)
            .select("item_id"),
            on="item_id",
            how="semi",
        )
        user = cast(int, candidates["user_id"][0])
        offset = cast(int, candidates["anchor_view_offset_us"][0])
        ids = cast("list[int]", candidates["item_id"].to_list())
        request = ShortlistRequest(key, user, anchor, offset, len(ids))
        scores = _scores(
            _HistoryIndex(events),
            _recent_history(events, {user}),
            set(ids),
            request,
            self.history_weight,
        )
        return pl.Series("score", [scores.get(item, 0.0) for item in ids])
