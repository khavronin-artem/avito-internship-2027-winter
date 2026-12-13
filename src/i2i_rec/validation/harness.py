"""Fit, rank and evaluate point-in-time recommendation requests."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from logging import getLogger
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import cast

import polars as pl
from sklearn.base import clone

from i2i_rec.models import (
    BaseRecommender,
    CatalogKey,
    PredictionBatch,
    ShortlistRequest,
    TrainingSnapshot,
)
from i2i_rec.pipelines.rank import (
    MAX_RECOMMENDATIONS,
    build_pool,
    excluded_items,
    rank_items,
    write_answer,
)
from i2i_rec.validation.metrics import K_NDCG, K_RECALL, ndcg_at_k, recall_at_k
from i2i_rec.validation.split import (
    DAY_US,
    TRAIN_GAP_US,
    Split,
    build_split,
    contacts_by_user,
)

type Request = tuple[int, int, int, int | None, int | None]

_INVALID_REQUESTS = (
    "Submission anchor offsets must be in the final six hours of history"
)
_INVALID_DEPTH = "Metric ranking depths must be positive"
_EMPTY_CUTOFFS = "Rolling validation requires at least one cutoff"
_LOG = getLogger(__name__)


@dataclass(frozen=True)
class CandidateQuality:
    """Request-macro shortlist recall and best possible reranked NDCG@10."""

    recall: float
    oracle_ndcg_at_10: float


@dataclass(frozen=True)
class ValidationResult:
    """Request-macro metrics; both are undefined when no request is scored."""

    ndcg: float | None
    recall: float | None
    n_scored: int
    n_skipped: int
    candidate_quality: dict[int, CandidateQuality] = field(default_factory=dict)


@dataclass(frozen=True)
class RollingResult:
    """Per-cutoff metrics and the equal-weight mean of nonempty folds."""

    per_cutoff: dict[int, ValidationResult]
    ndcg: float | None
    recall: float | None


@dataclass(frozen=True)
class _Ranker:
    model: BaseRecommender
    pools: dict[CatalogKey, pl.DataFrame]
    contacts: dict[int, set[int]]
    history: pl.LazyFrame

    def rank(self, request: Request, k: int) -> list[int]:
        """Score a single request.

        Returns:
            Up to ``k`` eligible item IDs in ranked order.
        """
        user, anchor, offset, microcat, region = request
        if microcat is None:
            return []
        key = (microcat, region)
        shard = self.pools.get(key)
        if shard is None:
            return []
        contacted = self.contacts.get(user, set())
        excluded = excluded_items(anchor, contacted)
        # At most len(excluded) higher-ranked items can be removed.
        shortlist = self.model.shortlist_for_anchor(
            key, shard, anchor, offset, k + len(excluded)
        )
        if shortlist is not None:
            return [item for item in shortlist if item not in excluded][:k]
        pool = build_pool(anchor, shard, contacted)
        if pool.is_empty():
            return []
        candidates = pool.with_columns(
            user_id=pl.lit(user, dtype=pl.Int32),
            anchor_item_id=pl.lit(anchor, dtype=pl.Int32),
            anchor_view_offset_us=pl.lit(offset, dtype=pl.Int64),
        )
        scores = self.model.predict(
            PredictionBatch(candidates, self.history.filter(pl.col("ts") < offset))
        )
        return rank_items(pool, scores, k)

    def rank_many(self, requests: Iterator[Request], k: int) -> Iterator[list[int]]:
        """Rank requests in order with the shared candidate exclusions.

        Yields:
            Up to ``k`` eligible IDs per request.
        """
        if not self.model.batch_shortlists:
            for request in requests:
                yield self.rank(request, k)
            return

        batch: list[ShortlistRequest] = []
        indices: list[int] = []
        rankings: list[list[int]] = []
        for index, (user, anchor, offset, microcat, region) in enumerate(requests):
            rankings.append([])
            if microcat is None or (microcat, region) not in self.pools:
                continue
            excluded = excluded_items(anchor, self.contacts.get(user, set()))
            batch.append(
                ShortlistRequest(
                    (microcat, region), user, anchor, offset, k + len(excluded)
                )
            )
            indices.append(index)

        shortlists = self.model.shortlist_requests(batch, self.pools)
        for index, row, shortlist in zip(indices, batch, shortlists, strict=True):
            excluded = excluded_items(row.anchor, self.contacts.get(row.user, set()))
            rankings[index] = [item for item in shortlist if item not in excluded][:k]
        yield from rankings

    def submission_rankings(self, requests: pl.DataFrame) -> Iterator[list[int]]:
        """Rank in the model's preferred order.

        Yields:
            Item IDs for each request in checker row order.
        """
        order = _request_order(self.model)
        if len(order) == 0:
            yield from self.rank_many(
                cast("Iterator[Request]", requests.iter_rows()), MAX_RECOMMENDATIONS
            )
            return
        rankings: list[list[int]] = [[] for _ in range(requests.height)]
        ordered = cast(
            "Iterator[tuple[int, int, int, int, int | None, int | None]]",
            requests.with_row_index().sort(order).iter_rows(),
        )
        for index, user, anchor, offset, microcat, region in ordered:
            rankings[index] = self.rank(
                (user, anchor, offset, microcat, region), MAX_RECOMMENDATIONS
            )
        yield from rankings


def _pools(items: pl.DataFrame) -> dict[CatalogKey, pl.DataFrame]:
    return cast(
        "dict[CatalogKey, pl.DataFrame]",
        items.partition_by("microcat_id", "region_id", as_dict=True),
    )


def _request_order(model: BaseRecommender) -> list[str]:
    order = ["microcat_id", "region_id"] if model.catalog_order_requests else []
    if model.chronological_requests:
        order.append("anchor_view_offset_us")
    return order


def _labeled_requests(
    requests: pl.DataFrame, split: Split
) -> Iterator[tuple[Request, set[int]]]:
    for request in cast("Iterator[Request]", requests.iter_rows()):
        user, anchor, _, microcat, region = request
        if microcat is not None:
            relevant = split.labels.get((user, microcat, region), set()) - {anchor}
            if len(relevant) > 0:
                yield request, relevant


def run_validation(
    model: BaseRecommender,
    split: Split,
    *,
    ndcg_k: int = K_NDCG,
    recall_k: int = K_RECALL,
    candidate_depths: Sequence[int] = (),
) -> ValidationResult:
    """Fit a snapshot model and score requests with eligible first contacts.

    Returns:
        Macro-averaged metrics and scored/skipped request counts.

    Raises:
        ValueError: If either metric depth is nonpositive.
    """
    if min(ndcg_k, recall_k, *candidate_depths) <= 0:
        raise ValueError(_INVALID_DEPTH)
    items = split.items.collect()
    _ = model.fit(TrainingSnapshot(split.train, items))
    model.log_anchor_coverage(split.requests["anchor_item_id"])
    model.prepare_requests(split.history, split.requests)
    ranker = _Ranker(model, _pools(items), split.already_messaged, split.history)
    ndcg_total = recall_total = 0.0
    candidate_recall = dict.fromkeys(candidate_depths, 0.0)
    oracle_ndcg = dict.fromkeys(candidate_depths, 0.0)
    n_scored = 0
    requests = split.requests.sort(_request_order(model))
    started = perf_counter()
    labeled = list(_labeled_requests(requests, split))
    ranked_requests = ranker.rank_many(
        (request for request, _ in labeled), max(ndcg_k, recall_k, *candidate_depths)
    )
    for (_, relevant), ranked in zip(labeled, ranked_requests, strict=True):
        ndcg_total += ndcg_at_k(ranked, relevant, ndcg_k)
        recall_total += recall_at_k(ranked, relevant, recall_k)
        for depth in candidate_recall:
            retrieved = relevant.intersection(ranked[:depth])
            candidate_recall[depth] += len(retrieved) / len(relevant)
            oracle_ndcg[depth] += ndcg_at_k(tuple(retrieved), relevant, K_NDCG)
        n_scored += 1

    _LOG.info(
        "Ranked and evaluated %d requests in %.1f s", n_scored, perf_counter() - started
    )
    return ValidationResult(
        ndcg_total / n_scored if n_scored > 0 else None,
        recall_total / n_scored if n_scored > 0 else None,
        n_scored,
        split.requests.height - n_scored,
        {
            depth: CandidateQuality(total / n_scored, oracle_ndcg[depth] / n_scored)
            for depth, total in candidate_recall.items()
            if n_scored > 0
        },
    )


# Keep both window overrides explicit and keyword-only for callers.
def run_validation_multi(  # ruff: ignore[too-many-parameters]
    model: BaseRecommender,
    interactions: pl.LazyFrame,
    items: pl.LazyFrame,
    cutoffs_us: Sequence[int],
    *,
    request_window_us: int = TRAIN_GAP_US,
    label_window_us: int = DAY_US,
    candidate_depths: Sequence[int] = (),
) -> RollingResult:
    """Fit a fresh estimator clone on each cutoff's training snapshot.

    Returns:
        Each fold's metrics and the mean across folds with scored requests.

    Raises:
        ValueError: If no cutoffs are provided.
    """
    if len(cutoffs_us) == 0:
        raise ValueError(_EMPTY_CUTOFFS)

    per_cutoff = {
        cutoff: run_validation(
            cast(BaseRecommender, clone(model)),
            build_split(
                interactions,
                items,
                cutoff,
                request_window_us=request_window_us,
                label_window_us=label_window_us,
            ),
            candidate_depths=candidate_depths,
        )
        for cutoff in dict.fromkeys(cutoffs_us)
    }
    ndcg = [result.ndcg for result in per_cutoff.values() if result.ndcg is not None]
    recall = [
        result.recall for result in per_cutoff.values() if result.recall is not None
    ]
    return RollingResult(
        per_cutoff,
        mean(ndcg) if len(ndcg) > 0 else None,
        mean(recall) if len(recall) > 0 else None,
    )


def prepare_submission(
    interactions: pl.LazyFrame,
    catalog: pl.DataFrame,
    requests: tuple[pl.LazyFrame] | tuple[pl.LazyFrame, pl.LazyFrame],
) -> tuple[pl.LazyFrame, list[pl.DataFrame], dict[int, set[int]]]:
    """Prepare the T=0 history, catalog-backed requests, and contact exclusions.

    Returns:
        History, main/extra request frames in input order, and contacts by user.

    Raises:
        ValueError: If supplied anchors are outside the supported request window.
    """
    history = interactions.filter(pl.col("ts") < 0)
    attrs = catalog.lazy().select(
        pl.col("item_id").alias("anchor_item_id"), "microcat_id", "region_id"
    )
    request_sets = [
        frame.join(attrs, on="anchor_item_id", how="left", maintain_order="left")
        .select(
            "request_id",
            "user_id",
            "anchor_item_id",
            "anchor_view_offset_us",
            "microcat_id",
            "region_id",
        )
        .collect()
        for frame in requests
    ]
    if any(
        not frame.filter(
            ~pl.col("anchor_view_offset_us").is_between(-TRAIN_GAP_US, 0, closed="left")
            | pl.col("anchor_view_offset_us").is_null()
        ).is_empty()
        for frame in request_sets
    ):
        raise ValueError(_INVALID_REQUESTS)
    users = (
        pl.concat([frame.select("user_id") for frame in request_sets]).unique().lazy()
    )
    contacts = contacts_by_user(
        history.filter(pl.col("event_type") == "first_text_message").join(
            users, on="user_id", how="semi"
        )
    )
    return history, request_sets, contacts


def write_answers(
    model: BaseRecommender,
    interactions: pl.LazyFrame,
    items: pl.LazyFrame,
    requests: tuple[pl.LazyFrame] | tuple[pl.LazyFrame, pl.LazyFrame],
    output_dir: Path,
) -> tuple[Path, ...]:
    """Fit the submission snapshot, then export the main/extra checker files.

    Returns:
        Paths to the completed checker files, in request table order.
    """
    catalog = items.collect()
    history, request_sets, contacts = prepare_submission(
        interactions, catalog, requests
    )
    _ = model.fit(
        TrainingSnapshot(history.filter(pl.col("ts") < -TRAIN_GAP_US), catalog)
    )
    model.prepare_requests(
        history,
        pl.concat([frame.drop("request_id") for frame in request_sets])
        if model.batch_shortlists
        else request_sets[0],
    )
    ranker = _Ranker(model, _pools(catalog), contacts, history)
    output_dir.mkdir(parents=True, exist_ok=True)
    filenames = ("answer.csv", "answer_extra.csv")[: len(requests)]
    answers = tuple(output_dir / name for name in filenames)
    with TemporaryDirectory(dir=output_dir) as staging:
        for path, frame in zip(answers, request_sets, strict=True):
            model.log_anchor_coverage(frame["anchor_item_id"])
            request_ids = cast("list[str]", frame["request_id"].to_list())
            rankings = ranker.submission_rankings(frame.drop("request_id"))
            started = perf_counter()
            write_answer(request_ids, rankings, Path(staging) / path.name)
            _LOG.info(
                "Ranked and wrote %s in %.1f s", path.name, perf_counter() - started
            )
        for path in answers:
            _ = (Path(staging) / path.name).replace(path)
    return answers
