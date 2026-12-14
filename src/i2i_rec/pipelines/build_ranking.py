"""Build and cache point-in-time ranker inputs from canonical Parquet."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from logging import getLogger
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import cast

import polars as pl

from i2i_rec.als import ALSRecommender
from i2i_rec.item2vec import Item2VecRecommender
from i2i_rec.models import CatalogKey, TrainingSnapshot
from i2i_rec.personalized import PersonalizedRecommender, partition_history
from i2i_rec.pipelines.ranking_shard import (
    FEATURE_SCHEMA,
    LIMIT,
    RequestRow,
    ShardJob,
    ShardResult,
    Targets,
    build_shard,
)
from i2i_rec.validation.harness import prepare_submission
from i2i_rec.validation.split import TRAIN_GAP_US, Split

_LOG = getLogger(__name__)
_VERSION = 2
_GROUP = ("microcat_id", "region_id")
_LABEL_KEYS = ("user_id", *_GROUP, "candidate_item_id")
_REQUEST_COLUMNS = (
    "request_set",
    "request_id",
    "user_id",
    "anchor_item_id",
    "anchor_view_offset_us",
)
_EMBEDDING_FEATURES = {"mf_similarity": pl.Float32, "item2vec_cosine": pl.Float32}


@dataclass(frozen=True)
class RankingInput:
    """Snapshots and requests for one collection cutoff."""

    cutoff: int
    snapshot: TrainingSnapshot
    history: pl.LazyFrame
    requests: dict[str, pl.DataFrame]
    contacts: dict[int, set[int]]
    labels: Targets | None


def historical_input(split: Split) -> RankingInput:
    """Assign stable IDs from the unique canonical view key.

    Returns:
        Historical input with fold-specific requests, snapshot, and labels.
    """
    requests = split.requests.with_columns(
        request_id=pl.concat_str(
            "user_id", "anchor_item_id", "anchor_view_offset_us", separator=":"
        )
    )
    return RankingInput(
        split.cutoff_us,
        TrainingSnapshot(split.train, split.items.collect()),
        split.history,
        {"historical": requests},
        split.already_messaged,
        split.labels,
    )


def submission_input(
    interactions: pl.LazyFrame,
    items: pl.LazyFrame,
    requests: tuple[pl.LazyFrame] | tuple[pl.LazyFrame, pl.LazyFrame],
) -> RankingInput:
    """Keep platform request IDs and prepare unlabeled T=0 inputs.

    Returns:
        Shared inputs for the requested platform request sets.
    """
    catalog = items.collect()
    history, frames, contacts = prepare_submission(interactions, catalog, requests)
    return RankingInput(
        0,
        TrainingSnapshot(history.filter(pl.col("ts") < -TRAIN_GAP_US), catalog),
        history,
        dict(zip(("main", "extra")[: len(frames)], frames, strict=True)),
        contacts,
        None,
    )


def _jobs(source: RankingInput, path: Path, weight: float) -> Iterator[ShardJob]:
    requests = pl.concat(
        [
            frame.with_columns(
                request_set=pl.lit(name),
                request_id=pl.col("request_id").cast(pl.String),
            )
            for name, frame in source.requests.items()
        ]
    )
    shard_ids = partition_history(
        source.history, source.snapshot.items, requests, path / "history"
    )
    pools = cast(
        "dict[CatalogKey, pl.DataFrame]",
        source.snapshot.items.select("item_id", *_GROUP).partition_by(
            *_GROUP, as_dict=True
        ),
    )
    shards = cast(
        "dict[CatalogKey, pl.DataFrame]",
        requests.drop_nulls("microcat_id").partition_by(*_GROUP, as_dict=True),
    )
    targets = source.labels if source.labels is not None else {}
    for key, shard in sorted(shards.items(), key=lambda row: -row[1].height):
        number = shard_ids[key]
        rows = cast(
            "list[RequestRow]",
            shard.sort("anchor_view_offset_us", "request_id")
            .select(*_REQUEST_COLUMNS)
            .rows(),
        )
        users = {row[2] for row in rows}
        yield ShardJob(
            key,
            path / "history" / f"shard_id={number}",
            path / f"shard-{number}",
            pools[key]["item_id"],
            rows,
            {user: source.contacts[user] for user in users if user in source.contacts},
            {
                (user, *key): targets[user, *key]
                for user in users
                if (user, *key) in targets
            },
            weight,
        )


def _score_jobs(jobs: Iterator[ShardJob], workers: int) -> Iterator[ShardResult]:
    if workers == 1:
        yield from map(build_shard, jobs)
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn")
        ) as executor:
            yield from executor.map(build_shard, jobs)


def _add_embeddings(
    path: Path, als: ALSRecommender, item2vec: Item2VecRecommender
) -> None:
    rows = pl.read_parquet(path)
    anchors, items = rows["anchor_item_id"], rows["candidate_item_id"]
    features = rows.with_columns(
        als.score_pairs(anchors, items).alias("mf_similarity"),
        item2vec.score_pairs(anchors, items).alias("item2vec_cosine"),
    )
    features.write_parquet(path)


def _attach_labels(rows: pl.LazyFrame, labels: Targets) -> pl.LazyFrame:
    targets = (
        pl.DataFrame(
            [
                (user, microcat, region, item)
                for (user, microcat, region), items in labels.items()
                for item in items
            ],
            schema=dict.fromkeys(_LABEL_KEYS, pl.Int32),
            orient="row",
        )
        .lazy()
        .with_columns(label=pl.lit(True))
    )
    return rows.join(
        targets, on=_LABEL_KEYS, how="left", nulls_equal=True
    ).with_columns(pl.col("label").fill_null(False))


def _write_relevance(frame: pl.DataFrame, labels: Targets, path: Path) -> None:
    requests = frame.select("request_id", "user_id", "anchor_item_id", *_GROUP)
    keys = cast("Iterator[tuple[str, int, int, int, int | None]]", requests.iter_rows())
    counts = []
    for request_id, user, anchor, microcat, region in keys:
        items = labels.get((user, microcat, region), set())
        counts.append((request_id, len(items) - int(anchor in items)))
    pl.DataFrame(
        counts,
        schema={"request_id": pl.String, "relevant_count": pl.UInt32},
        orient="row",
    ).write_parquet(path)


def _materialize(
    source: RankingInput, model: PersonalizedRecommender, stage: Path, output: Path
) -> dict[str, float]:
    als = ALSRecommender().fit(source.snapshot)
    item2vec = Item2VecRecommender().fit(source.snapshot)
    _LOG.info("Prepared snapshot embeddings for T=%d", source.cutoff)
    parts: list[Path] = []
    totals: defaultdict[str, float] = defaultdict(float)
    evaluated = 0
    jobs = _jobs(source, stage, model.history_weight)
    for shard, result in enumerate(_score_jobs(jobs, model.workers), 1):
        for path in result.paths:
            _add_embeddings(path, als, item2vec)
        parts.extend(result.paths)
        evaluated += result.evaluated
        for metric, value in result.totals.items():
            totals[metric] += value
        if shard % 100 == 0:
            _LOG.info("Scored %d catalog shards", shard)

    rows = (
        pl.scan_parquet(parts, hive_partitioning=False)
        if len(parts) > 0
        else pl.LazyFrame(schema={**FEATURE_SCHEMA, **_EMBEDDING_FEATURES})
    )
    metrics = {metric: value / evaluated for metric, value in totals.items()}
    metrics["evaluated_requests"] = float(evaluated)
    for name, frame in source.requests.items():
        path = output / f"{name}.parquet"
        selected = rows.filter(pl.col("request_set") == name).drop("request_set")
        if source.labels is not None:
            selected = _attach_labels(selected, source.labels)
            _write_relevance(frame, source.labels, output / f"{name}_relevance.parquet")
        selected.sink_parquet(path)
        metrics[f"{name}_requests"] = float(frame.height)
        metrics[f"{name}_bytes"] = float(path.stat().st_size)
        metrics[f"{name}_rows"] = float(
            cast(int, pl.scan_parquet(path).select(pl.len()).collect().item())
        )
    return metrics


def build_cache(
    source: RankingInput,
    model: PersonalizedRecommender,
    root: Path,
    provenance: dict[str, object],
) -> tuple[Path, dict[str, float]]:
    """Cache complete builds by their settings and input identity.

    Returns:
        Cache directory and the persisted build and candidate metrics.

    Raises:
        OSError: If the atomic publication failed and no complete build exists.
    """
    identity = {
        **provenance,
        "version": _VERSION,
        "cutoff_us": source.cutoff,
        "request_sets": sorted(source.requests),
        "candidate_limit": LIMIT,
        "personalized": cast("dict[str, object]", model.get_params()),  # pyrefly: ignore[partially-unknown-type]
        "als": cast("dict[str, object]", ALSRecommender().get_params()),  # pyrefly: ignore[partially-unknown-type]
        "item2vec": cast("dict[str, object]", Item2VecRecommender().get_params()),  # pyrefly: ignore[partially-unknown-type]
    }
    fingerprint = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    parent = root / f"t{source.cutoff}"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / fingerprint
    metadata = destination / "metadata.json"
    if not metadata.is_file():
        started = perf_counter()
        with TemporaryDirectory(dir=parent) as temporary:
            stage = Path(temporary)
            output = stage / "result"
            output.mkdir()
            metrics = _materialize(source, model, stage, output)
            metrics["build_seconds"] = perf_counter() - started
            dataset = {
                "path": destination.relative_to(root).as_posix(),
                "files": {
                    path.name: path.stat().st_size for path in output.glob("*.parquet")
                },
            }
            _ = (output / metadata.name).write_text(
                json.dumps(
                    {"identity": identity, "metrics": metrics, "dataset": dataset},
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            try:
                _ = output.rename(destination)
            except OSError:
                if not metadata.is_file():
                    raise
    report = cast("dict[str, object]", json.loads(metadata.read_text(encoding="utf-8")))
    return destination, cast("dict[str, float]", report["metrics"])
