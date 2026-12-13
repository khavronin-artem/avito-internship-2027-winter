"""Run configured rolling validation, or export both checker answers."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import hydra
import polars as pl
from hydra.utils import instantiate
from omegaconf import DictConfig

from i2i_rec.config import DataConfig, ValidationConfig, read_section
from i2i_rec.data.io import PROJECT_ROOT, data_path
from i2i_rec.models import BaseRecommender
from i2i_rec.validation.harness import run_validation_multi, write_answers
from i2i_rec.validation.split import DAY_US, HOUR_US

_INVALID_MODEL = "model must be a configuration mapping"
_INVALID_TARGET = "model._target_ must be a class path"
_INVALID_OUTPUT = "answers_dir must be a path"
_INVALID_ESTIMATOR = "model must instantiate a BaseRecommender"


@hydra.main(config_path=str(PROJECT_ROOT / "configs"), config_name="run")
def main(cfg: DictConfig) -> None:
    """Run rolling validation or export checker answers from a composed config.

    Raises:
        TypeError: If the model settings, estimator or output path has an invalid type.
    """
    model_cfg: object = cfg["model"]
    if not isinstance(model_cfg, DictConfig):
        raise TypeError(_INVALID_MODEL)
    target: object = model_cfg["_target_"]
    if not isinstance(target, str):
        raise TypeError(_INVALID_TARGET)
    model: object = instantiate(model_cfg, _execution_whitelist_=target)
    if not isinstance(model, BaseRecommender):
        raise TypeError(_INVALID_ESTIMATOR)
    data = read_section(cfg, "data", DataConfig)
    interactions = pl.scan_parquet(data_path(data.interim.interactions))
    items = pl.scan_parquet(data_path(data.interim.items))
    output_dir: object = cfg["answers_dir"]
    if output_dir is not None:
        if not isinstance(output_dir, str):
            raise TypeError(_INVALID_OUTPUT)
        _ = write_answers(
            model,
            interactions,
            items,
            (
                pl.scan_parquet(data_path(data.raw.requests)),
                pl.scan_parquet(data_path(data.raw.requests_extra)),
            ),
            Path(output_dir),
        )
        return

    validation = read_section(cfg, "validation", ValidationConfig)
    result = run_validation_multi(
        model,
        interactions,
        items,
        [-day * DAY_US for day in validation.days],
        request_window_us=validation.request_hours * HOUR_US,
        label_window_us=validation.label_hours * HOUR_US,
    )
    _ = sys.stdout.write(json.dumps(asdict(result), indent=2) + "\n")


if __name__ == "__main__":
    main()
