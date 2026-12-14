"""Download published ranking datasets using MLflow run metadata."""

from __future__ import annotations

import json
import re
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import cast

from omegaconf import OmegaConf

_REMOTE_REPO = PurePosixPath("/srv/i2i/repo")
_LOCAL_DATASETS = Path("data/processed/ranking")
_NO_DATASETS = "No ranking datasets are recorded for this run."
_INVALID_ROOT = "The run's ranking_dir must be inside the VM repository."
_INVALID_MANIFEST = "Invalid ranking dataset path or file inventory."


def _remote_root(artifacts: Path) -> PurePosixPath:
    config = OmegaConf.load(artifacts / "config.yaml")
    ranking_dir: object = OmegaConf.select(config, "ranking_dir")
    if not isinstance(ranking_dir, str) or len(ranking_dir) == 0:
        raise ValueError(_NO_DATASETS)
    path = _REMOTE_REPO / ranking_dir
    if not path.is_relative_to(_REMOTE_REPO) or ".." in path.parts:
        raise ValueError(_INVALID_ROOT)
    return path


def _dataset(metadata: Path) -> tuple[PurePosixPath, dict[str, int], bool]:
    report = cast("dict[str, object]", json.loads(metadata.read_text(encoding="utf-8")))
    manifest = cast("dict[str, object] | None", report.get("dataset"))
    if manifest is None:
        # Older runs recorded the cache identity and candidate sizes, but no manifest.
        identity = cast("dict[str, object]", report["identity"])
        fingerprint = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        path = PurePosixPath(f"t{identity['cutoff_us']}") / fingerprint
        sizes = cast("dict[str, float]", report["metrics"])
        files = {
            f"{name}.parquet": int(sizes[f"{name}_bytes"])
            for name in cast("list[str]", identity["request_sets"])
        }
    else:
        path = PurePosixPath(cast(str, manifest["path"]))
        files = cast("dict[str, int]", manifest["files"])
    if (
        re.fullmatch(r"t-?[0-9]+/[0-9a-f]{64}", path.as_posix()) is None
        or len(files) == 0
        or any(
            re.fullmatch(r"[a-z][a-z0-9_]*\.parquet", name) is None
            or type(size) is not int
            or size <= 0
            for name, size in files.items()
        )
    ):
        raise ValueError(_INVALID_MANIFEST)
    return path, files, manifest is None


def _verify(directory: Path, files: dict[str, int]) -> None:
    for name, size in files.items():
        path = directory / name
        if not path.is_file() or path.is_symlink() or path.stat().st_size != size:
            message = f"Missing or incomplete dataset file: {path}"
            raise ValueError(message)
    metadata = directory / "metadata.json"
    if not metadata.is_file() or metadata.is_symlink():
        message = f"Missing dataset metadata: {metadata}"
        raise ValueError(message)


def _download(
    host: str,
    source: PurePosixPath,
    destination: Path,
    files: dict[str, int],
    *,
    legacy: bool,
) -> None:
    if not destination.resolve().is_relative_to(_LOCAL_DATASETS.resolve()):
        raise ValueError(_INVALID_MANIFEST)
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        includes = (
            ["--include=/*.parquet"]
            if legacy
            else [f"--include=/{name}" for name in files]
        )
        with TemporaryDirectory(dir=destination.parent) as temporary:
            stage = Path(temporary)
            _ = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
                [  # ruff: ignore[start-process-with-partial-path]
                    "rsync",
                    "-as",
                    "--partial-dir=.rsync-partial",
                    "-e",
                    "rsync-ssh",
                    "--include=/metadata.json",
                    *includes,
                    "--exclude=*",
                    "--",
                    f"{host}:{source}/",
                    f"{stage}/",
                ],
                check=True,
            )
            _verify(stage, files)
            try:
                _ = stage.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
    _verify(destination, files)
    _ = sys.stdout.write(f"{destination}\n")


def pull(artifacts: Path, host: str) -> None:
    """Copy every dataset for one run without replacing existing local data.

    Raises:
        ValueError: If the run has no datasets.
    """
    manifests = sorted(artifacts.glob("cutoff_*/metadata.json"))
    if len(manifests) == 0:
        raise ValueError(_NO_DATASETS)
    root = _remote_root(artifacts)
    for metadata in manifests:
        relative, files, legacy = _dataset(metadata)
        _download(
            host, root / relative, _LOCAL_DATASETS / relative, files, legacy=legacy
        )


if __name__ == "__main__":
    try:
        pull(Path(sys.argv[1]), sys.argv[2])
    except ValueError as error:
        raise SystemExit(str(error)) from error
