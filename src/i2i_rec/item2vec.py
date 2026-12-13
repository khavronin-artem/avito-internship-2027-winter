"""Train skip-gram over chronological user histories on disk."""

from __future__ import annotations

from logging import getLogger
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Self, cast, override

import numpy as np
import polars as pl
from gensim.models.word2vec import Word2Vec
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from i2i_rec.embeddings import EmbeddingRecommender
from i2i_rec.models import TrainingSnapshot

_LOG = getLogger(__name__)
_USER_BUCKETS = 128


def _write_corpus(interactions: pl.LazyFrame, corpus: Path) -> None:
    """Write one space-delimited sequence per user without collecting all events."""
    # Corpus workers can start at any byte; a token suffix isn't an ID.
    token = pl.lit("i") + pl.col("item_id").cast(pl.String)
    with TemporaryDirectory(dir=corpus.parent) as temp, corpus.open("wb") as output:
        partitions = Path(temp)
        interactions.select(
            "user_id", "ts", "item_id", bucket=pl.col("user_id").hash() % _USER_BUCKETS
        ).sink_parquet(
            pl.PartitionBy(partitions, key="bucket", include_key=False),
            mkdir=True,
            maintain_order=False,
        )
        for bucket in sorted(partitions.glob("bucket=*")):
            (
                pl.scan_parquet(bucket / "*.parquet", hive_partitioning=False)
                .sort("user_id", "ts", "item_id")
                .group_by("user_id", maintain_order=True)
                .agg(session=token.str.join(" "))
                .select("session")
                .sink_csv(output, include_header=False, quote_style="never")
            )


class Item2VecRecommender(EmbeddingRecommender):
    """Train skip-gram once per point-in-time snapshot."""

    def __init__(  # ruff: ignore[too-many-parameters]
        self,
        *,
        vector_size: int = 64,
        window: int = 3,
        epochs: int = 5,
        min_count: int = 3,
        negative: int = 5,
        workers: int = 8,
    ) -> None:
        """Set the Word2Vec training parameters."""
        super().__init__()
        self.vector_size = vector_size
        self.window = window
        self.epochs = epochs
        self.min_count = min_count
        self.negative = negative
        self.workers = workers

    @override
    def fit(self, x: TrainingSnapshot, y: pl.Series | None = None) -> Self:
        """Fit on chronological histories, keeping only vectors for retrieval.

        Returns:
            This fitted estimator.
        """
        with TemporaryDirectory(prefix="item2vec-") as temp:
            corpus = Path(temp) / "sessions.txt"
            started = perf_counter()
            _write_corpus(x.interactions, corpus)
            _LOG.info("Item2Vec corpus built in %.1f s", perf_counter() - started)
            started = perf_counter()
            ids, vectors = self._train(corpus)
            _LOG.info(
                "Item2Vec trained %d embeddings in %.1f s",
                ids.size,
                perf_counter() - started,
            )
        self._set_embeddings(ids, vectors)
        return self

    def _train(self, corpus: Path) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
        model = Word2Vec(
            sg=1,
            vector_size=self.vector_size,
            window=self.window,
            epochs=self.epochs,
            min_count=self.min_count,
            negative=self.negative,
            workers=self.workers,
        )
        _ = model.build_vocab(corpus_file=str(corpus))  # pyrefly: ignore[partially-unknown-type]
        keys = cast("list[str]", model.wv.index_to_key)
        if len(keys) == 0:
            return np.ndarray(0, dtype=np.int32), np.ndarray(
                (0, self.vector_size), dtype=np.float32
            )
        # Gensim already parallelizes training across its corpus workers.
        with threadpool_limits(limits=1, user_api="blas"):
            _ = model.train(  # pyrefly: ignore[partially-unknown-type]
                corpus_file=str(corpus),
                total_words=model.corpus_total_words,
                epochs=self.epochs,
            )
        ids = np.fromiter(  # pyrefly: ignore[partially-unknown-type]
            (int(key[1:]) for key in keys), dtype=np.int32, count=len(keys)
        )
        order = np.argsort(ids)
        vectors = cast("NDArray[np.float32]", model.wv.vectors)
        return ids[order], vectors[order]
