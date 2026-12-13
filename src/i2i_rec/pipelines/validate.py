"""Run configured rolling validation or export checker answers at T=0."""

from __future__ import annotations

import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from dataclasses import dataclass
from hashlib import file_digest
from logging import getLogger
from pathlib import Path
from typing import cast

import hydra
import mlflow
import polars as pl
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from i2i_rec.config import DataConfig, ValidationConfig, read_section
from i2i_rec.data.io import PROJECT_ROOT, data_path
from i2i_rec.models import BaseRecommender
from i2i_rec.personalized import PersonalizedRecommender
from i2i_rec.pipelines.build_ranking import (
    build_cache,
    historical_input,
    submission_input,
)
from i2i_rec.validation.harness import (
    RollingResult,
    run_validation_multi,
    write_answers,
)
from i2i_rec.validation.split import DAY_US, HOUR_US, build_split

_INVALID_MODEL = "model must be a configuration mapping"
_INVALID_TARGET = "model._target_ must be a class path"
_INVALID_OUTPUT = "answers_dir must be a path"
_INVALID_INCLUDE_EXTRA = "include_extra must be a boolean"
_EXTRA_REQUIRES_EXPORT = "include_extra=true requires a T=0 output mode"
_INVALID_ESTIMATOR = "model must instantiate a BaseRecommender"
_INVALID_RUN_ID = "validation_run_id must be a string"
_INVALID_RANKING = "ranking_dir must be a path and ranking_submission must be a boolean"
_INCOMPATIBLE_OUTPUT = "ranking requires ranking_dir and cannot use answers_dir"
_INVALID_RETRIEVER = "Ranking datasets require model=personalized"
_LOG = getLogger(__name__)


@dataclass(frozen=True)
class _Output:
    answers: str | None
    ranking: str | None
    submission: bool
    include_extra: bool
    validation_run_id: str | None


def _log_provenance(cfg: DictConfig, paths: dict[str, Path]) -> dict[str, object]:
    """Record the resolved settings in MLflow.

    Returns:
        Git revision and input fingerprints for the dataset cache.
    """
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],  # ruff: ignore[start-process-with-partial-path]
        cwd=PROJECT_ROOT,
        text=True,
    ).strip()
    _ = mlflow.set_tag("mlflow.source.git.commit", revision, synchronous=True)
    mlflow.log_text(OmegaConf.to_yaml(cfg, resolve=True), "config.yaml")
    inputs = {}
    for name, path in paths.items():
        with path.open("rb") as source:
            inputs[name] = {
                "path": str(path.resolve()),
                "sha256": file_digest(source, "sha256").hexdigest(),
            }
    mlflow.log_dict(inputs, "inputs.json")
    return {"revision": revision, "inputs": inputs}


def _log_validation(result: RollingResult) -> None:
    """Store fold and mean metrics, omitting undefined quality scores."""
    metrics = {"ndcg_at_10": result.ndcg, "recall_at_100": result.recall}
    for cutoff, fold in result.per_cutoff.items():
        prefix = f"cutoff_{cutoff}/"
        metrics.update(
            {
                f"{prefix}ndcg_at_10": fold.ndcg,
                f"{prefix}recall_at_100": fold.recall,
                f"{prefix}n_scored": float(fold.n_scored),
                f"{prefix}n_skipped": float(fold.n_skipped),
            }
        )
        for depth, quality in fold.candidate_quality.items():
            metrics[f"{prefix}candidate_recall_at_{depth}"] = quality.recall
            metrics[f"{prefix}oracle_ndcg_at_10_from_{depth}"] = (
                quality.oracle_ndcg_at_10
            )
    _ = mlflow.log_metrics(
        {name: value for name, value in metrics.items() if value is not None},
        synchronous=True,
    )


def _run_name(
    cfg: DictConfig, model: BaseRecommender, validation: ValidationConfig | None
) -> str:
    """Build the MLflow display name.

    Returns:
        The model variant, stage, cutoffs and optional repeat label.
    """
    variant: object = cfg.get("model_variant")
    label: object = cfg.get("run_label")
    model_name = (
        variant if isinstance(variant, str) and bool(variant) else type(model).__name__
    )
    if validation is None:
        name = f"{model_name} / export / T0"
    else:
        days = "-".join(str(day) for day in dict.fromkeys(validation.days))
        name = f"{model_name} / val / d{days}"
    return f"{name} / {label}" if label is not None else name


def _instantiate_model(cfg: DictConfig) -> BaseRecommender:
    model_cfg: object = cfg["model"]
    if not isinstance(model_cfg, DictConfig):
        raise TypeError(_INVALID_MODEL)
    target: object = model_cfg["_target_"]
    if not isinstance(target, str):
        raise TypeError(_INVALID_TARGET)
    model: object = instantiate(model_cfg, _execution_whitelist_=target)
    if not isinstance(model, BaseRecommender):
        raise TypeError(_INVALID_ESTIMATOR)
    return model


def _build_ranking(  # ruff: ignore[too-many-parameters]
    model: BaseRecommender,
    interactions: pl.LazyFrame,
    items: pl.LazyFrame,
    paths: dict[str, Path],
    *,
    target: Path,
    validation: ValidationConfig | None,
    provenance: dict[str, object],
) -> None:
    if not isinstance(model, PersonalizedRecommender):
        raise TypeError(_INVALID_RETRIEVER)
    if validation is None:
        main_requests = pl.scan_parquet(paths["requests"])
        extra = paths.get("requests_extra")
        sources = iter(
            (
                submission_input(
                    interactions,
                    items,
                    (main_requests, pl.scan_parquet(extra))
                    if extra is not None
                    else (main_requests,),
                ),
            )
        )
    else:
        provenance.update(
            request_hours=validation.request_hours, label_hours=validation.label_hours
        )
        sources = (
            historical_input(
                build_split(
                    interactions,
                    items,
                    -day * DAY_US,
                    request_window_us=validation.request_hours * HOUR_US,
                    label_window_us=validation.label_hours * HOUR_US,
                )
            )
            for day in dict.fromkeys(validation.days)
        )
    for source in sources:
        directory, metrics = build_cache(source, model, target, provenance)
        _ = mlflow.log_metrics(
            {
                f"cutoff_{source.cutoff}/{name}": value
                for name, value in metrics.items()
            },
            synchronous=True,
        )
        mlflow.log_artifact(str(directory / "metadata.json"), f"cutoff_{source.cutoff}")
        _LOG.info("Ranking dataset: %s", directory)


def _output(cfg: DictConfig) -> _Output:
    output_dir: object = cfg["answers_dir"]
    if output_dir is not None and not isinstance(output_dir, str):
        raise TypeError(_INVALID_OUTPUT)
    ranking_dir: object = cfg["ranking_dir"]
    ranking_submission: object = cfg["ranking_submission"]
    if (ranking_dir is not None and not isinstance(ranking_dir, str)) or not isinstance(
        ranking_submission, bool
    ):
        raise TypeError(_INVALID_RANKING)
    if (ranking_submission and ranking_dir is None) or (
        ranking_dir is not None and output_dir is not None
    ):
        raise ValueError(_INCOMPATIBLE_OUTPUT)
    submission = output_dir is not None or ranking_submission
    include_extra: object = cfg.get("include_extra", False)
    if not isinstance(include_extra, bool):
        raise TypeError(_INVALID_INCLUDE_EXTRA)
    if include_extra and not submission:
        raise ValueError(_EXTRA_REQUIRES_EXPORT)
    validation_run_id: object = cfg["validation_run_id"]
    if validation_run_id is not None and not isinstance(validation_run_id, str):
        raise TypeError(_INVALID_RUN_ID)
    return _Output(
        output_dir, ranking_dir, submission, include_extra, validation_run_id
    )


@hydra.main(config_path=str(PROJECT_ROOT / "configs"), config_name="run")
def main(cfg: DictConfig) -> None:
    """Run validation, build ranking features, or export checker answers."""
    model = _instantiate_model(cfg)
    data = read_section(cfg, "data", DataConfig)
    paths = {
        "interactions": data_path(data.interim.interactions),
        "items": data_path(data.interim.items),
    }
    interactions = pl.scan_parquet(paths["interactions"])
    items = pl.scan_parquet(paths["items"])
    output = _output(cfg)
    tags: dict[str, str] = {
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}"
    }
    if output.submission:
        paths["requests"] = data_path(data.raw.requests)
        if output.include_extra:
            paths["requests_extra"] = data_path(data.raw.requests_extra)
        if output.validation_run_id is not None:
            tags["validation_run_id"] = output.validation_run_id
    validation = (
        read_section(cfg, "validation", ValidationConfig)
        if not output.submission
        else None
    )
    name = _run_name(cfg, model, validation)
    if output.ranking is not None:
        name += " / ranking dataset"
    with mlflow.start_run(run_name=name, tags=tags) as run:
        provenance = _log_provenance(cfg, paths)
        if output.ranking is not None:
            _build_ranking(
                model,
                interactions,
                items,
                paths,
                target=data_path(output.ranking),
                validation=validation,
                provenance=provenance,
            )
        elif validation is not None:
            result = run_validation_multi(
                model,
                interactions,
                items,
                [-day * DAY_US for day in validation.days],
                request_window_us=validation.request_hours * HOUR_US,
                label_window_us=validation.label_hours * HOUR_US,
                candidate_depths=validation.candidate_depths,
            )
            _log_validation(result)
        elif output.answers is not None:
            requests = pl.scan_parquet(paths["requests"])
            answers = write_answers(
                model,
                interactions,
                items,
                (requests, pl.scan_parquet(paths["requests_extra"]))
                if output.include_extra
                else (requests,),
                Path(output.answers),
            )
            for answer in answers:
                mlflow.log_artifact(str(answer))
    # MLflow's @searchable_attribute erases the annotated run_id type.
    run_id = cast(str, run.info.run_id)  # pyrefly: ignore[explicit-any-use]
    _ = sys.stdout.write(run_id + "\n")


if __name__ == "__main__":
    main()
