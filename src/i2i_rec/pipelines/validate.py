"""Run configured rolling validation or export checker answers at T=0."""

from __future__ import annotations

import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from hashlib import file_digest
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
from i2i_rec.validation.harness import (
    RollingResult,
    run_validation_multi,
    write_answers,
)
from i2i_rec.validation.split import DAY_US, HOUR_US

_INVALID_MODEL = "model must be a configuration mapping"
_INVALID_TARGET = "model._target_ must be a class path"
_INVALID_OUTPUT = "answers_dir must be a path"
_INVALID_INCLUDE_EXTRA = "include_extra must be a boolean"
_EXTRA_REQUIRES_EXPORT = "include_extra=true requires answers_dir for a T=0 export"
_INVALID_ESTIMATOR = "model must instantiate a BaseRecommender"
_INVALID_RUN_ID = "validation_run_id must be a string"


def _log_provenance(cfg: DictConfig, paths: dict[str, Path]) -> None:
    """Record the resolved settings and fingerprint the Parquet inputs."""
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


@hydra.main(config_path=str(PROJECT_ROOT / "configs"), config_name="run")
def main(cfg: DictConfig) -> None:
    """Run rolling validation or export checker answers from a composed config.

    Raises:
        TypeError: If a model or export setting has an invalid type.
        ValueError: If extended requests are enabled without an export.
    """
    model = _instantiate_model(cfg)
    data = read_section(cfg, "data", DataConfig)
    paths = {
        "interactions": data_path(data.interim.interactions),
        "items": data_path(data.interim.items),
    }
    interactions = pl.scan_parquet(paths["interactions"])
    items = pl.scan_parquet(paths["items"])
    output_dir: object = cfg["answers_dir"]
    include_extra: object = cfg.get("include_extra", False)
    if not isinstance(include_extra, bool):
        raise TypeError(_INVALID_INCLUDE_EXTRA)
    if include_extra and output_dir is None:
        raise ValueError(_EXTRA_REQUIRES_EXPORT)
    validation_run_id: object = cfg["validation_run_id"]
    if validation_run_id is not None and not isinstance(validation_run_id, str):
        raise TypeError(_INVALID_RUN_ID)
    tags: dict[str, str] = {
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}"
    }
    if output_dir is not None and not isinstance(output_dir, str):
        raise TypeError(_INVALID_OUTPUT)
    if output_dir is not None:
        paths["requests"] = data_path(data.raw.requests)
        if include_extra:
            paths["requests_extra"] = data_path(data.raw.requests_extra)
        if validation_run_id is not None:
            tags["validation_run_id"] = validation_run_id
    validation = (
        read_section(cfg, "validation", ValidationConfig)
        if output_dir is None
        else None
    )
    with mlflow.start_run(run_name=_run_name(cfg, model, validation), tags=tags) as run:
        _log_provenance(cfg, paths)
        if validation is not None:
            result = run_validation_multi(
                model,
                interactions,
                items,
                [-day * DAY_US for day in validation.days],
                request_window_us=validation.request_hours * HOUR_US,
                label_window_us=validation.label_hours * HOUR_US,
            )
            _log_validation(result)
        elif output_dir is not None:
            requests = pl.scan_parquet(paths["requests"])
            answers = write_answers(
                model,
                interactions,
                items,
                (requests, pl.scan_parquet(paths["requests_extra"]))
                if include_extra
                else (requests,),
                Path(output_dir),
            )
            for answer in answers:
                mlflow.log_artifact(str(answer))
    # MLflow's @searchable_attribute erases the annotated run_id type.
    run_id = cast(str, run.info.run_id)  # pyrefly: ignore[explicit-any-use]
    _ = sys.stdout.write(run_id + "\n")


if __name__ == "__main__":
    main()
