"""Cover the MLflow cloud download without an SSH connection."""

from __future__ import annotations

import os
import runpy
from pathlib import Path
from typing import TYPE_CHECKING, cast

import mlflow
from mlflow import MlflowClient

from i2i_rec.data.io import PROJECT_ROOT

if TYPE_CHECKING:
    from collections.abc import Callable

    import pytest


def test_pull_preserves_run_metadata_and_downloads_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep cloud IDs and lineage, skip running jobs, and retry without duplicates."""
    monkeypatch.chdir(tmp_path)
    cloud_db = tmp_path / "cloud.db"
    cloud = MlflowClient(tracking_uri=f"sqlite:///{cloud_db}")
    experiment = cloud.create_experiment("Source", "/srv/i2i/repo/mlruns/1")
    validation_id = cast("str", cloud.create_run(experiment).info.run_id)  # pyrefly: ignore[explicit-any-use]
    export_id = cast("str", cloud.create_run(experiment).info.run_id)  # pyrefly: ignore[explicit-any-use]
    _ = cloud.create_run(experiment)
    _ = cloud.log_metric(validation_id, "ndcg_at_10", 0.42)
    cloud.log_param(validation_id, "model", "itemknn")
    _ = cloud.set_tag(export_id, "validation_run_id", validation_id)
    cloud.set_terminated(validation_id)
    cloud.set_terminated(export_id)

    answers = tmp_path / "cloud-artifacts" / export_id / "artifacts"
    answers.mkdir(parents=True)
    for name in ("answer.csv", "answer_extra.csv"):
        _ = (answers / name).write_text("request_id,item_ids\nr,1\n", encoding="utf-8")
    fake_rsync = tmp_path / "rsync"
    _ = fake_rsync.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        "source_path=${@: -2:1}\n"
        "source_path=${source_path#*mlruns/1/}\n"
        'if [[ -d "$MOCK_ARTIFACTS/$source_path" ]]; then\n'
        '    cp -an "$MOCK_ARTIFACTS/$source_path" "${!#}"\n'
        "fi\n",
        encoding="utf-8",
    )
    fake_rsync.chmod(0o755)
    monkeypatch.setenv("MOCK_ARTIFACTS", str(answers.parents[1]))
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)

    module = runpy.run_path(str(PROJECT_ROOT / "infra/yandex/pull-mlflow.py"))
    pull = cast("Callable[[Path, str], None]", module["pull"])
    pull(cloud_db, "vm")
    pull(cloud_db, "vm")

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    local = MlflowClient(tracking_uri=uri)
    target = local.get_experiment_by_name("Yandex Cloud")
    assert target is not None
    runs = local.search_runs([target.experiment_id])
    assert {run.info.run_id for run in runs} == {validation_id, export_id}  # pyrefly: ignore[explicit-any-use]
    assert local.get_run(validation_id).data.metrics == {"ndcg_at_10": 0.42}
    assert local.get_run(validation_id).data.params == {"model": "itemknn"}
    assert local.get_run(export_id).data.tags["validation_run_id"] == validation_id
    for name in ("answer.csv", "answer_extra.csv"):
        artifact = mlflow.artifacts.download_artifacts(
            run_id=export_id, artifact_path=name, tracking_uri=uri
        )
        assert (
            Path(artifact).read_text(encoding="utf-8") == "request_id,item_ids\nr,1\n"
        )
