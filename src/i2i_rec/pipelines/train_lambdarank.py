"""Fit LambdaRank, optionally compare with retrieval, and rerank main T=0."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from json import dumps
from logging import INFO, basicConfig, getLogger
from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import lightgbm as lgb
import numpy as np
import polars as pl
from numpy.typing import NDArray

from i2i_rec.pipelines.rank import MAX_RECOMMENDATIONS, write_answer

FEATURES = (
    "retrieval_rank",
    "popularity_7d",
    "covisitation_jaccard",
    "itemknn_cosine",
    "history_similarity",
    "mf_similarity",
    "item2vec_cosine",
)
_MAX_ANSWER_BYTES = 5_000_000
_NO_GROUPS = "No training request has both a positive and a negative candidate"
_OVERSIZE = "answer.csv exceeds the 5 MB submission limit"
_EMPTY_VALIDATION = "Holdout relevance must contain at least one relevant request"
_LOG = getLogger(__name__)


class _Arguments(Namespace):
    historical: Path
    additional_train: list[Path]
    main_candidates: Path
    requests: Path
    output: Path
    threads: int
    validation: Path | None
    relevance: Path | None


def _features(rows: pl.DataFrame) -> NDArray[np.float32]:
    return rows.select(pl.col(*FEATURES).cast(pl.Float32)).to_numpy()


def _fit(paths: list[Path], threads: int) -> lgb.Booster:
    candidates = pl.scan_parquet(paths)
    usable = (
        candidates.group_by("request_id")
        .agg(positive=pl.col("label").any(), negative=(~pl.col("label")).any())
        .filter(pl.col("positive") & pl.col("negative"))
        .select("request_id")
    )
    rows = (
        candidates.select("request_id", "label", *FEATURES)
        .join(usable, on="request_id", how="semi")
        .sort("request_id", "retrieval_rank")
        .collect(engine="streaming")
    )
    if rows.is_empty():
        raise ValueError(_NO_GROUPS)
    sizes = rows["request_id"].rle().struct.field("len").cast(pl.Int32).to_numpy()
    _LOG.info("Fitting LambdaRank: %d groups, %d candidates", sizes.size, rows.height)
    data = lgb.Dataset(
        _features(rows),
        label=rows["label"].cast(pl.UInt8).to_numpy(),
        group=sizes,
        feature_name=list(FEATURES),
    )
    return lgb.train(  # pyrefly: ignore[partially-unknown-type]
        {
            "objective": "lambdarank",
            "lambdarank_truncation_level": 13,
            "learning_rate": 0.05,
            "num_leaves": 15,
            "num_threads": threads,
            "force_col_wise": True,
            "seed": 0,
            "verbosity": -1,
        },
        data,
        num_boost_round=80,
    )


def _score(model: lgb.Booster, rows: pl.DataFrame, threads: int) -> pl.DataFrame:
    if rows.is_empty():
        return rows.with_columns(pl.Series("_score", [], dtype=pl.Float64))
    scores = cast(
        "NDArray[np.float64]", model.predict(_features(rows), num_threads=threads)
    )
    return rows.with_columns(_score=pl.Series(scores))


def _dcg(labels: Sequence[bool]) -> float:
    return sum(1 / log2(rank + 2) for rank, relevant in enumerate(labels) if relevant)


def _evaluate(
    model: lgb.Booster, candidates: Path, relevance: Path, threads: int
) -> dict[str, float | int]:
    requests = pl.read_parquet(relevance).filter(pl.col("relevant_count") > 0)
    if requests.is_empty():
        raise ValueError(_EMPTY_VALIDATION)
    rows = (
        pl.scan_parquet(candidates)
        .select("request_id", "label", *FEATURES)
        .join(requests.lazy().select("request_id"), on="request_id", how="semi")
        .collect(engine="streaming")
    )
    rankings = (
        _score(model, rows, threads)
        .group_by("request_id")
        .agg(
            retrieval=pl.col("label")
            .sort_by("retrieval_rank")
            .head(MAX_RECOMMENDATIONS),
            reranked=pl.col("label")
            .sort_by(["_score", "retrieval_rank"], descending=[True, False])
            .head(MAX_RECOMMENDATIONS),
        )
    )
    evaluated = requests.join(rankings, on="request_id", how="left", validate="1:1")
    usable = evaluated.select("relevant_count", "retrieval", "reranked")
    retrieval_score = reranked_score = 0.0
    for count, retrieval, reranked in cast(
        "list[tuple[int, list[bool] | None, list[bool] | None]]", usable.rows()
    ):
        ideal = _dcg([True] * min(count, MAX_RECOMMENDATIONS))
        retrieval_score += _dcg(retrieval if retrieval is not None else ()) / ideal
        reranked_score += _dcg(reranked if reranked is not None else ()) / ideal
    return {
        "requests": requests.height,
        "retrieval_ndcg_at_10": retrieval_score / requests.height,
        "lambdarank_ndcg_at_10": reranked_score / requests.height,
    }


def _submit(
    model: lgb.Booster, main: Path, requests: Path, output: Path, threads: int
) -> None:
    rows = pl.read_parquet(main, columns=["request_id", "candidate_item_id", *FEATURES])
    ranked = (
        _score(model, rows, threads)
        .group_by("request_id")
        .agg(
            pl.col("candidate_item_id")
            .sort_by(["_score", "retrieval_rank"], descending=[True, False])
            .head(MAX_RECOMMENDATIONS)
        )
    )
    requests_in_order = pl.read_parquet(requests, columns=["request_id"]).join(
        ranked, on="request_id", how="left", maintain_order="left", validate="1:1"
    )
    ids = cast("list[str]", requests_in_order["request_id"].to_list())
    items = cast(
        "list[list[int] | None]", requests_in_order["candidate_item_id"].to_list()
    )
    write_answer(ids, (row if row is not None else [] for row in items), output)
    if output.stat().st_size > _MAX_ANSWER_BYTES:
        raise ValueError(_OVERSIZE)
    _LOG.info("Wrote %d main requests (%d bytes)", len(ids), output.stat().st_size)


def main() -> None:
    """Train and write the model, main checker CSV, and optional holdout metrics."""
    basicConfig(level=INFO, format="%(message)s")
    parser = ArgumentParser(description=__doc__)
    _ = parser.add_argument("historical", type=Path)
    _ = parser.add_argument("main_candidates", type=Path)
    _ = parser.add_argument("requests", type=Path)
    _ = parser.add_argument("output", type=Path)
    _ = parser.add_argument("--threads", type=int, default=4)
    _ = parser.add_argument(
        "--additional-train", action="append", type=Path, default=[]
    )
    _ = parser.add_argument("--validation", type=Path)
    _ = parser.add_argument("--relevance", type=Path)
    args = _Arguments()
    _ = parser.parse_args(namespace=args)
    if (args.validation is None) != (args.relevance is None):
        parser.error("--validation and --relevance must be supplied together")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    model = _fit([args.historical, *args.additional_train], args.threads)
    with TemporaryDirectory(dir=output) as temp:
        path = Path(temp)
        _ = model.save_model(path / "lambdarank.txt")
        if args.validation is not None and args.relevance is not None:
            metrics = _evaluate(model, args.validation, args.relevance, args.threads)
            _LOG.info("Holdout: %s", metrics)
            _ = (path / "holdout.json").write_text(dumps(metrics, indent=2) + "\n")
            _ = (path / "holdout.json").replace(output / "holdout.json")
        _submit(
            model,
            args.main_candidates,
            args.requests,
            path / "answer.csv",
            args.threads,
        )
        _ = (path / "lambdarank.txt").replace(output / "lambdarank.txt")
        _ = (path / "answer.csv").replace(output / "answer.csv")


if __name__ == "__main__":
    main()
