"""Check chronological corpus construction and checker ranking."""

from pathlib import Path
from typing import cast

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from i2i_rec.item2vec import Item2VecRecommender, _write_corpus  # ruff: ignore[import-private-name]
from i2i_rec.models import PredictionBatch, TrainingSnapshot
from i2i_rec.validation.harness import write_answers
from i2i_rec.validation.split import TRAIN_GAP_US


def test_write_corpus(tmp_path: Path) -> None:
    """Keep signed IDs, users, chronological ties and repeated events."""
    history = pl.LazyFrame(
        {
            "user_id": [2, 1, 1, 2, 1, 1],
            "ts": [1, 5, 1, 0, 1, 7],
            "item_id": [7, -9, 5, -3, -9, -9],
        }
    )
    corpus = tmp_path / "corpus.txt"
    _write_corpus(history, corpus)
    assert sorted(corpus.read_text(encoding="utf-8").splitlines()) == [
        "i-3 i7",
        "i-9 i5 i-9 i-9",
    ]
    _write_corpus(history.limit(0), corpus)
    assert corpus.stat().st_size == 0


def test_train_item2vec_and_refit_empty() -> None:
    """Fit real skip-gram vectors, then ensure an empty fit clears them."""
    history = pl.LazyFrame(
        {"user_id": [1, 1, 1, 2, 2, 2], "ts": [1, 2, 3] * 2, "item_id": [-1, 2, 3] * 2}
    )
    candidates = pl.DataFrame(
        {
            "anchor_item_id": [-1, -1],
            "item_id": pl.Series([2, 4], dtype=pl.Int32),
        }
    )
    model = Item2VecRecommender(vector_size=4, min_count=2, workers=1)
    _ = model.fit(TrainingSnapshot(history, candidates))
    batch = PredictionBatch(candidates, history)
    warm, cold = cast("list[float]", model.predict(batch).to_list())
    assert np.isfinite(warm)
    assert cold == -np.inf
    _ = model.fit(TrainingSnapshot(history.limit(0), candidates))
    assert model.predict(batch).to_list() == [0, 0]


def test_item2vec_checker_neighbors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use fixed vectors to check exact order and the checker's exclusions."""
    items = pl.DataFrame(
        {
            "item_id": [1, 2, 3, 4, 5, 6, 7],
            "microcat_id": [1, 1, 1, 1, 1, 2, 1],
            "region_id": [None, None, None, None, 2, None, None],
        }
    ).cast({"item_id": pl.Int32})
    offsets = [-TRAIN_GAP_US - 1, -2, -1]
    history = pl.LazyFrame(
        {
            "user_id": [1, 1, 1],
            "item_id": [7, 2, 3],
            "ts": offsets,
            "event_type": ["view", "first_text_message", "view"],
        },
        schema_overrides={"item_id": pl.Int32, "user_id": pl.Int32},
    )

    def fixed_vectors(
        _model: Item2VecRecommender, corpus: Path
    ) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
        # Only the first history event precedes the training boundary.
        assert corpus.read_text(encoding="utf-8") == "i7\n"
        return (
            np.asarray([1, 2, 3, 5, 6, 7], dtype=np.int32),  # pyrefly: ignore[partially-unknown-type]
            np.asarray(  # pyrefly: ignore[partially-unknown-type]
                [[1, 0], [1, 1], [1, 1], [1, 0], [1, 0], [-1, 0]], dtype=np.float32
            ),
        )

    monkeypatch.setattr(Item2VecRecommender, "_train", fixed_vectors)
    requests = pl.LazyFrame(
        {
            "request_id": ["warm", "cold"],
            "user_id": [1, 1],
            "anchor_item_id": pl.Series([1, 4], dtype=pl.Int32),
            "anchor_view_offset_us": [-1, -1],
        }
    )
    main, extra = write_answers(
        Item2VecRecommender(),
        history,
        items.lazy(),
        (requests, requests.reverse()),
        tmp_path,
    )
    assert main.read_text(encoding="utf-8").splitlines() == [
        "request_id,item_ids",
        "warm,3 7 4",
        "cold,1 3 7",
    ]
    assert extra.read_text(encoding="utf-8").splitlines() == [
        "request_id,item_ids",
        "cold,1 3 7",
        "warm,3 7 4",
    ]
