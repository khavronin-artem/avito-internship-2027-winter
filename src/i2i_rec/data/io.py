"""Repository-relative paths for the data pipelines."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def data_path(path: str | Path) -> Path:
    """Resolve a configured data path.

    Returns:
        The absolute path, interpreting relative paths from the repository root.
    """
    return PROJECT_ROOT / path
