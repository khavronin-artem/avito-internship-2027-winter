"""Train CPU ALS on a fixed snapshot and rank by item-factor cosine."""

from __future__ import annotations

from collections import OrderedDict
from typing import ClassVar, Self, cast, override

import numpy as np
import polars as pl
from implicit.als import AlternatingLeastSquares
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # pyrefly: ignore[untyped-import]
from threadpoolctl import threadpool_limits

from i2i_rec.models import (
    BaseRecommender,
    CatalogKey,
    PredictionBatch,
    TrainingSnapshot,
)

_CACHE_DEPTH = 128
_CACHE_ANCHORS = 2048


def _training_matrix(
    snapshot: TrainingSnapshot,
) -> tuple[NDArray[np.int32], csr_matrix]:
    """Build compact, binary CSR rows from distinct active user–item pairs.

    Returns:
        Sorted item IDs in matrix column order and the user–item matrix.
    """
    pairs = (
        snapshot.interactions.select("user_id", "item_id")
        .filter(pl.col("item_id").is_in(snapshot.items["item_id"].implode()))
        .sort("user_id", "item_id")
        .filter(
            pl.col("user_id").ne_missing(pl.col("user_id").shift())
            | pl.col("item_id").ne_missing(pl.col("item_id").shift())
        )
        .collect(engine="streaming")
    )
    items = pairs["item_id"]
    item_ids = items.unique().sort()
    indices = item_ids.search_sorted(items).cast(pl.Int32).to_numpy(writable=True)
    row_sizes = pairs["user_id"].rle().struct.field("len").to_numpy()
    indptr = np.ndarray(len(row_sizes) + 1, dtype=np.int32)
    indptr[0] = 0
    _ = row_sizes.cumsum(out=indptr[1:])  # pyrefly: ignore[partially-unknown-type]
    values = np.ndarray(len(indices), dtype=np.float32)
    values.fill(1)
    return item_ids.to_numpy(), csr_matrix(
        (values, indices, indptr),
        shape=(len(row_sizes), len(item_ids)),
        copy=False,
    )


class ALSRecommender(BaseRecommender):
    """Use fixed item factors for every request after the training cutoff."""

    catalog_order_requests: ClassVar[bool] = True

    def __init__(
        self,
        *,
        factors: int = 16,
        iterations: int = 8,
        regularization: float = 0.1,
        num_threads: int = 4,
    ) -> None:
        """Set the factor size, solver iterations, regularization and CPU threads."""
        self.factors = factors
        self.iterations = iterations
        self.regularization = regularization
        self.num_threads = num_threads
        self._item_ids: NDArray[np.int32] = np.ndarray(0, dtype=np.int32)
        self._item_factors: NDArray[np.float32] = np.ndarray((0, 0), dtype=np.float32)
        self._key: CatalogKey | None = None
        self._shard_ids: NDArray[np.int32] = np.ndarray(0, dtype=np.int32)
        self._shard_factors = np.ndarray((0, 0), dtype=np.float32)
        self._shard_known = np.ndarray(0, dtype=np.bool_)
        self._cache: OrderedDict[int, list[int]] = OrderedDict()

    @override
    def fit(self, x: TrainingSnapshot, y: pl.Series | None = None) -> Self:
        """Fit CPU ALS, keeping only unit-length item factors for retrieval.

        Returns:
            This fitted estimator.
        """
        self._key = None
        self._cache.clear()
        self._shard_factors = np.ndarray((0, 0), dtype=np.float32)
        item_ids, matrix = _training_matrix(x)
        factors = np.ndarray((0, self.factors), dtype=np.float32)
        if item_ids.size > 0:
            # ALS already uses OpenMP; nested BLAS threads oversubscribe the CPU.
            with threadpool_limits(limits=1, user_api="blas"):
                model = AlternatingLeastSquares(
                    factors=self.factors,
                    iterations=self.iterations,
                    regularization=self.regularization,
                    num_threads=self.num_threads,
                    random_state=0,
                    use_gpu=False,
                )
                model.fit(matrix, show_progress=False)  # pyrefly: ignore[partially-unknown-type]
            factors = cast(
                "NDArray[np.float32]",
                model.item_factors,  # pyrefly: ignore[partially-unknown-type]
            )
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
        return self

    def _anchor_row(self, item: int) -> int | None:
        row = int(self._item_ids.searchsorted(item))
        if row < len(self._item_ids) and self._item_ids[row] == item:
            return row
        return None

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
