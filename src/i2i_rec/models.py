"""Estimator inputs shared by offline validation and submission."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Self

import polars as pl
from sklearn.base import BaseEstimator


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

    @abstractmethod
    def fit(self, x: TrainingSnapshot, y: pl.Series | None = None) -> Self:
        """Replace learned state from the given snapshot.

        Returns:
            This fitted estimator.
        """

    @abstractmethod
    def predict(self, x: PredictionBatch) -> pl.Series:
        """Score a request's candidate rows.

        Returns:
            One score per candidate row, in input order.
        """
