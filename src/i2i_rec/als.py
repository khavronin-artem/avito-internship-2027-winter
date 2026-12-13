"""Train CPU ALS on a fixed snapshot and rank by item-factor cosine."""

from __future__ import annotations

from typing import Self, cast, override

import numpy as np
import polars as pl
from implicit.als import AlternatingLeastSquares
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # pyrefly: ignore[untyped-import]
from threadpoolctl import threadpool_limits

from i2i_rec.embeddings import EmbeddingRecommender
from i2i_rec.models import TrainingSnapshot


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


class ALSRecommender(EmbeddingRecommender):
    """Use fixed item factors for every request after the training cutoff."""

    def __init__(
        self,
        *,
        factors: int = 16,
        iterations: int = 8,
        regularization: float = 0.1,
        num_threads: int = 4,
    ) -> None:
        """Set the factor size, solver iterations, regularization and CPU threads."""
        super().__init__()
        self.factors = factors
        self.iterations = iterations
        self.regularization = regularization
        self.num_threads = num_threads

    @override
    def fit(self, x: TrainingSnapshot, y: pl.Series | None = None) -> Self:
        """Fit CPU ALS, keeping only unit-length item factors for retrieval.

        Returns:
            This fitted estimator.
        """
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
        self._set_embeddings(item_ids, factors)
        return self
