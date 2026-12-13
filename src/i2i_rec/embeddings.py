"""Rank fixed-snapshot item embeddings by exact cosine within a catalog shard."""

from __future__ import annotations

from abc import ABC
from collections import OrderedDict
from logging import getLogger
from typing import ClassVar, cast, override

import numpy as np
import polars as pl
from numpy.typing import NDArray

from i2i_rec.models import (
    BaseRecommender,
    CatalogKey,
    PredictionBatch,
)

_CACHE_DEPTH = 128
_CACHE_ANCHORS = 2048
_LOG = getLogger(__name__)


class EmbeddingRecommender(BaseRecommender, ABC):
    """Use fixed item vectors for every request after the training cutoff."""

    catalog_order_requests: ClassVar[bool] = True

    def __init__(self) -> None:
        """Initialize an empty embedding index."""
        self._item_ids: NDArray[np.int32] = np.ndarray(0, dtype=np.int32)
        self._item_factors: NDArray[np.float32] = np.ndarray((0, 0), dtype=np.float32)
        self._key: CatalogKey | None = None
        self._shard_ids: NDArray[np.int32] = np.ndarray(0, dtype=np.int32)
        self._shard_factors = np.ndarray((0, 0), dtype=np.float32)
        self._shard_known = np.ndarray(0, dtype=np.bool_)
        self._cache: OrderedDict[int, list[int]] = OrderedDict()

    def _set_embeddings(
        self, item_ids: NDArray[np.int32], factors: NDArray[np.float32]
    ) -> None:
        """Replace the index from sorted IDs and normalize the corresponding vectors."""
        if item_ids.size > 0:
            squared = cast(
                "NDArray[np.float32]", np.einsum("ij,ij->i", factors, factors)
            )
            norms = np.sqrt(squared)
            usable = np.isfinite(norms) & (norms > 0)
            if not bool(usable.all()):
                item_ids = item_ids[usable]
                factors = factors[usable]
                norms = norms[usable]
            factors /= norms[:, None]
        self._item_ids, self._item_factors = item_ids, factors
        self._key = None
        self._cache.clear()
        self._shard_factors = np.ndarray((0, 0), dtype=np.float32)

    def _anchor_row(self, item: int) -> int | None:
        row = int(self._item_ids.searchsorted(item))
        if row < len(self._item_ids) and self._item_ids[row] == item:
            return row
        return None

    @override
    def log_anchor_coverage(self, anchors: pl.Series) -> None:
        """Count requests whose anchor has a usable embedding."""
        covered = anchors.is_in(pl.Series(self._item_ids).implode()).sum()
        _LOG.info("Embedding coverage: %d/%d request anchors", covered, len(anchors))

    def _candidate_factors(
        self, ids: NDArray[np.int32]
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        rows = self._item_ids.searchsorted(ids)
        _ = rows.clip(max=len(self._item_ids) - 1, out=rows)
        return self._item_factors[rows], self._item_ids[rows] == ids

    def _scores(
        self, anchor: int, factors: NDArray[np.float32], known: NDArray[np.bool_]
    ) -> NDArray[np.float32]:
        anchor_factors = cast("NDArray[np.float32]", self._item_factors[anchor])
        scores = cast(
            "NDArray[np.float32]", np.einsum("ij,j->i", factors, anchor_factors)
        )
        scores[~known] = -np.inf
        return scores

    @override
    def predict(self, x: PredictionBatch) -> pl.Series:
        """Score in candidate-row order, placing unknown items after learned ones.

        Returns:
            Cosine scores, or equal scores for an anchor without a factor.
        """
        candidates = x.candidates
        if not candidates.is_empty():
            anchor = self._anchor_row(cast("int", candidates["anchor_item_id"][0]))
            if anchor is not None:
                ids = candidates["item_id"].to_numpy()
                factors, known = self._candidate_factors(ids)
                return pl.Series("score", self._scores(anchor, factors, known))
        return pl.repeat(0, candidates.height, dtype=pl.Float32, eager=True)

    def score_pairs(self, anchors: pl.Series, items: pl.Series) -> pl.Series:
        """Score bounded batches of anchor–candidate pairs.

        Returns:
            Cosine similarities, with nulls for missing vectors.
        """
        if self._item_ids.size == 0:
            return pl.Series("score", [None] * len(items), dtype=pl.Float32)
        a, anchor_known = self._candidate_factors(anchors.to_numpy())
        b, item_known = self._candidate_factors(items.to_numpy())
        scores = cast("NDArray[np.float32]", np.einsum("ij,ij->i", a, b))
        return pl.Series("score", scores).set(
            pl.Series(~(anchor_known & item_known)), None
        )

    @override
    def shortlist_for_anchor(
        self,
        key: CatalogKey,
        shard: pl.DataFrame,
        anchor_item_id: int,
        _anchor_us: int,
        limit: int,
        /,
    ) -> list[int]:
        """Return exact shard-local neighbors for the shared exclusion step.

        Returns:
            Candidate IDs by cosine and then ascending item ID. Cold anchors
            use ascending item ID; cold candidates backfill scored neighbors.
        """
        if key != self._key:
            self._key = key
            self._cache.clear()
            self._shard_ids = shard["item_id"].sort().to_numpy()
            if self._item_ids.size > 0:
                self._shard_factors, self._shard_known = self._candidate_factors(
                    self._shard_ids
                )
        anchor = self._anchor_row(anchor_item_id)
        if anchor is None:
            return cast("list[int]", self._shard_ids[:limit].tolist())
        if limit <= _CACHE_DEPTH and anchor_item_id in self._cache:
            self._cache.move_to_end(anchor_item_id)
            return self._cache[anchor_item_id][:limit]

        scores = self._scores(anchor, self._shard_factors, self._shard_known)
        depth = _CACHE_DEPTH if limit <= _CACHE_DEPTH else limit
        if len(scores) > depth:
            boundary = len(scores) - depth
            threshold = float(
                cast("np.float32", np.partition(scores, boundary)[boundary])
            )
            higher = np.flatnonzero(scores > threshold)
            # Shard rows are in item-ID order, including ties at the cutoff.
            tied = np.flatnonzero(np.equal(scores, threshold))[: depth - len(higher)]
            rows = np.concatenate((higher, tied))  # pyrefly: ignore[partially-unknown-type]
        else:
            rows = np.arange(len(scores))  # pyrefly: ignore[partially-unknown-type]
        ids = self._shard_ids[rows]
        result: list[int] = ids[np.lexsort((ids, -scores[rows]))].tolist()
        if limit <= _CACHE_DEPTH:
            self._cache[anchor_item_id] = result
            if len(self._cache) > _CACHE_ANCHORS:
                _ = self._cache.popitem(last=False)
        return result[:limit]
