"""Estimator inputs shared by offline validation and submission."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Self

import polars as pl
from sklearn.base import BaseEstimator

type CatalogKey = tuple[int, int | None]


@dataclass(frozen=True, slots=True)
class ShortlistRequest:
    """One request and its pre-exclusion shortlist depth."""

    key: CatalogKey
    user: int
    anchor: int
    offset: int
    limit: int


@dataclass(frozen=True)
class TrainingSnapshot:
    """Lazy interactions before the training cutoff, and the active catalog."""

    interactions: pl.LazyFrame
    items: pl.DataFrame


@dataclass(frozen=True)
class PredictionBatch:
    """Candidate rows for one request and lazy history strictly before its anchor."""

    candidates: pl.DataFrame
    history: pl.LazyFrame


class BaseRecommender(BaseEstimator, ABC):
    """Use sklearn's estimator lifecycle with point-in-time Polars inputs."""

    # Checker output stays in input order regardless of scoring order.
    chronological_requests: ClassVar[bool] = False
    catalog_order_requests: ClassVar[bool] = False
    batch_shortlists: ClassVar[bool] = False

    @abstractmethod
    def fit(self, x: TrainingSnapshot, y: pl.Series | None = None) -> Self:
        """Replace learned state from the given snapshot.

        Returns:
            This fitted estimator.
        """

    def prepare_history(self, history: pl.LazyFrame) -> None:
        """Optionally index history after fit for use across requests.

        The index can include events after individual anchors. A model using it
        must still enforce the strict anchor boundary when scoring.
        """

    def log_anchor_coverage(self, anchors: pl.Series) -> None:
        """Optionally report how many request anchors the fitted model can score."""

    def prepare_requests(
        self, history: pl.LazyFrame, _requests: pl.DataFrame, /
    ) -> None:
        """Prepare history for requests with canonical anchor catalog columns."""
        self.prepare_history(history)

    def shortlist_requests(
        self,
        _requests: Sequence[ShortlistRequest],
        _pools: dict[CatalogKey, pl.DataFrame],
        /,
    ) -> list[list[int]]:
        """Return one pre-exclusion shortlist per request, in input order.

        Returns:
            Shortlists ranked by score, breaking ties by ascending item ID.

        Raises:
            NotImplementedError: If the model has no batch shortlist implementation.
        """
        raise NotImplementedError

    def shortlist(  # ruff: ignore[unused-self]
        self,
        _key: CatalogKey,
        _shard: pl.DataFrame,
        _anchor_us: int,
        _limit: int,
        /,
    ) -> list[int] | None:
        """Optionally return the exact top items in a canonical catalog shard.

        Returns:
            Item IDs before exclusions in score order with ties broken by
            ascending ID, or None to score the filtered pool with predict.
        """
        return None

    def shortlist_for_anchor(
        self,
        key: CatalogKey,
        shard: pl.DataFrame,
        _anchor_item_id: int,
        anchor_us: int,
        limit: int,
        /,
    ) -> list[int] | None:
        """Allow anchor-dependent models to provide an exact shard shortlist.

        Returns:
            The same pre-exclusion ranking as ``shortlist``, or None.
        """
        return self.shortlist(key, shard, anchor_us, limit)

    @abstractmethod
    def predict(self, x: PredictionBatch) -> pl.Series:
        """Score a request's candidate rows.

        Returns:
            One score per candidate row, in input order.
        """
