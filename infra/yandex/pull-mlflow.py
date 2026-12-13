"""Copy terminal recommendation runs from a Yandex Cloud MLflow snapshot."""

from __future__ import annotations

import re
import sqlite3
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from contextlib import closing
from pathlib import Path
from typing import cast

from mlflow import MlflowClient

_EXPERIMENT = "Yandex Cloud"
_ARTIFACT_ROOT = "/srv/i2i/tracking/mlruns"
_INVALID_SOURCE = "Unexpected cloud artifact path for run"
_INVALID_DESTINATION = "Yandex Cloud experiment must store artifacts in local mlruns/"
_SCHEMA_MISMATCH = "Local and cloud MLflow SQLite schema versions differ"


def pull(snapshot: Path, host: str) -> None:
    """Copy artifacts and merge run history into the local SQLite store.

    Raises:
        ValueError: If the artifact destination or SQLite schema is unsupported.
    """
    db = Path("mlflow.db").resolve()
    client = MlflowClient(tracking_uri=f"sqlite:///{db}")
    experiment = client.get_experiment_by_name(_EXPERIMENT)
    if experiment is None:
        experiment_id = client.create_experiment(_EXPERIMENT)
        experiment = client.get_experiment(experiment_id)
    destination = Path(experiment.artifact_location.removeprefix("file://")).resolve()
    if not destination.is_relative_to(Path("mlruns").resolve()):
        raise ValueError(_INVALID_DESTINATION)

    with closing(sqlite3.connect(db)) as connection:
        _ = connection.execute("PRAGMA foreign_keys = ON")
        _ = connection.execute("ATTACH DATABASE ? AS cloud", (str(snapshot),))
        cloud_version = cast(
            "tuple[str] | None",
            connection.execute(
                "SELECT version_num FROM cloud.alembic_version"
            ).fetchone(),
        )
        local_version = cast(
            "tuple[str] | None",
            connection.execute(
                "SELECT version_num FROM main.alembic_version"
            ).fetchone(),
        )
        if cloud_version != local_version:
            raise ValueError(_SCHEMA_MISMATCH)
        candidates = cast(
            "list[tuple[str, int, str]]",
            connection.execute(
                """
                SELECT run_uuid, experiment_id, artifact_uri FROM cloud.runs
                WHERE lifecycle_stage = 'active'
                  AND status IN ('FINISHED', 'FAILED', 'KILLED')
                ORDER BY start_time, run_uuid
                """
            ).fetchall(),
        )
        for run_id, source_experiment, uri in candidates:
            _copy_artifacts(host, destination, run_id, source_experiment, uri)
        with connection:
            new_runs = sum(
                _copy_run(connection, experiment.experiment_id, destination, run_id)
                for run_id, _, _ in candidates
            )

    _ = sys.stdout.write(
        f"{_EXPERIMENT}: {new_runs} new run(s); {len(candidates)} checked.\n"
    )
    for run_id, _, _ in candidates:
        for name in ("answer.csv", "answer_extra.csv"):
            path = destination / run_id / "artifacts" / name
            if path.is_file():
                _ = sys.stdout.write(f"{path}\n")


def _copy_artifacts(
    host: str, destination: Path, run_id: str, source_experiment: int, uri: str
) -> None:
    """Download artifacts without replacing files already present locally.

    Raises:
        ValueError: If the source is outside the VM's MLflow artifact layout.
    """
    relative = f"{source_experiment}/{run_id}/artifacts"
    source = f"{_ARTIFACT_ROOT}/{relative}"
    valid_sources = {source, f"/srv/i2i/repo/mlruns/{relative}"}
    if (
        source_experiment < 0
        or re.fullmatch(r"[a-f0-9]{32}", run_id) is None
        or uri.removeprefix("file://") not in valid_sources
    ):
        message = f"{_INVALID_SOURCE} {run_id}: {uri}"
        raise ValueError(message)
    run_directory = destination / run_id
    run_directory.mkdir(parents=True, exist_ok=True)
    _ = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [  # ruff: ignore[start-process-with-partial-path]
            "rsync",
            "-a",
            "--ignore-existing",
            "--ignore-missing-args",
            "--partial-dir=.rsync-partial",
            "-e",
            "rsync-ssh",
            "--",
            f"{host}:{source}",
            str(run_directory) + "/",
        ],
        check=True,
    )


def _copy_run(
    connection: sqlite3.Connection, experiment_id: str, destination: Path, run_id: str
) -> int:
    """Copy the run and its metrics, parameters and tags.

    Returns:
        One for a new run and zero if the run already existed.
    """
    inserted = connection.execute(
        """
        INSERT INTO main.runs
        SELECT run_uuid, name, source_type, source_name, entry_point_name, user_id,
               status, start_time, end_time, source_version, lifecycle_stage, ?, ?,
               deleted_time
        FROM cloud.runs WHERE run_uuid = ?
        ON CONFLICT(run_uuid) DO NOTHING
        """,
        (str(destination / run_id / "artifacts"), experiment_id, run_id),
    ).rowcount
    if inserted == 0:
        return 0
    for table in ("metrics", "latest_metrics", "tags", "params"):
        _ = connection.execute(
            f"INSERT INTO main.{table} SELECT * FROM cloud.{table} WHERE run_uuid = ?",  # ruff: ignore[suspicious-sql-string-construction]
            (run_id,),
        )
    return inserted


if __name__ == "__main__":
    pull(Path(sys.argv[1]), sys.argv[2])
