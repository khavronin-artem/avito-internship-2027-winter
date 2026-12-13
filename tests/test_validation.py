"""Tests for the local validation harness (T-008)."""

from __future__ import annotations

import json
import math
from hashlib import sha256
from pathlib import Path
from typing import Self, cast, override

import mlflow
import polars as pl
import pytest
from hydra import compose, initialize_config_dir
from mlflow import MlflowClient
from omegaconf import OmegaConf

from i2i_rec.data.clean import clean_interactions, clean_items
from i2i_rec.data.io import PROJECT_ROOT
from i2i_rec.models import BaseRecommender, PredictionBatch, TrainingSnapshot
from i2i_rec.pipelines.rank import build_pool, rank_items, write_answer
from i2i_rec.pipelines.validate import main as validate
from i2i_rec.popularity import PopularityRecommender
from i2i_rec.validation.harness import (
    run_validation,
    run_validation_multi,
    write_answers,
)
from i2i_rec.validation.metrics import ndcg_at_k, recall_at_k
from i2i_rec.validation.split import (
    DAY_US,
    HOUR_US,
    TRAIN_GAP_US,
    build_split,
)

EVENT_TYPES = ["view", "favorite", "first_text_message"]

H = HOUR_US
T = -24 * H  # -24h: the largest allowed cutoff (train < -30h, requests (-30h, -24h]).


@pytest.fixture
def items() -> pl.LazyFrame:
    """Build the fixture catalog.

    Returns:
        Catalog covering several pairs and a null region.
    """
    return clean_items(
        pl.DataFrame(
            {
                "item_id": [100, 101, 102, 103, 200, 104, 105],
                "microcat_id": [1, 1, 1, 1, 2, 1, 1],
                "location_id": [0, 0, 0, 0, 0, 0, 0],
                "region_id": [10, 10, 10, 11, 10, None, None],
            }
        ).lazy()
    )


@pytest.fixture
def interactions() -> pl.LazyFrame:
    """Build the fixture interaction log.

    Returns:
        Interactions spanning all three windows.
    """
    return clean_interactions(
        pl.DataFrame(
            {
                "user_id": [1, 1, 1, 1, 1, 2, 3, 3, 4, 1],
                "item_id": [100, 200, 101, 102, 100, 100, 104, 105, 999, 101],
                "event_type": [
                    "view",
                    "view",
                    "first_text_message",
                    "first_text_message",
                    "first_text_message",
                    "view",
                    "view",
                    "first_text_message",
                    "view",
                    "view",
                ],
                "event_time_offset_us": [
                    -26 * H,
                    -25 * H,
                    -20 * H,
                    -25 * H,
                    -22 * H,
                    -27 * H,
                    -26 * H,
                    -20 * H,
                    -26 * H,
                    -40 * H,
                ],
            }
        ).lazy(),
        EVENT_TYPES,
    )


def test_build_split_windows(items: pl.LazyFrame, interactions: pl.LazyFrame) -> None:
    """The split separates train, requests, labels and already-messaged correctly."""
    split = build_split(interactions, items, T)
    assert split.cutoff_us == T

    train = split.train.collect()
    assert train.height == 1
    assert train["item_id"].to_list() == [101]  # only the -40h view.

    requests = split.requests
    assert requests.columns == [
        "user_id",
        "anchor_item_id",
        "anchor_view_offset_us",
        "microcat_id",
        "region_id",
    ]
    pairs = set(
        zip(
            requests["user_id"].to_list(),
            requests["anchor_item_id"].to_list(),
            strict=True,
        )
    )
    assert pairs == {(1, 100), (1, 200), (2, 100), (3, 104)}
    assert (
        requests.filter(pl.col("anchor_item_id") == 200)["anchor_view_offset_us"][0]
        == -25 * H
    )

    assert split.labels == {(1, 1, 10): {100, 101}, (3, 1, None): {105}}
    assert split.already_messaged == {1: {102}}


def test_build_split_rejects_out_of_range_cutoff(
    items: pl.LazyFrame, interactions: pl.LazyFrame
) -> None:
    """A cutoff that would push labels outside the history is rejected."""
    with pytest.raises(ValueError, match="labels must fit in history"):
        _ = build_split(interactions, items, -1)
    with pytest.raises(ValueError, match="labels must fit in history"):
        _ = build_split(interactions, items, -29 * DAY_US)


def test_build_split_boundaries(items: pl.LazyFrame) -> None:
    """Check exact split edges and that a repeat contact cannot become a label."""
    cutoff = -2 * DAY_US
    raw = clean_interactions(
        pl.DataFrame(
            {
                "user_id": [1] * 7,
                "item_id": [100, 100, 102, 102, 101, 103, 105],
                "event_type": ["view"] * 2 + ["first_text_message"] * 5,
                "event_time_offset_us": [
                    cutoff,
                    cutoff - TRAIN_GAP_US,
                    cutoff,
                    cutoff + 1,
                    cutoff + DAY_US,
                    cutoff + DAY_US + 1,
                    cutoff + 1,
                ],
            }
        ).lazy(),
        EVENT_TYPES,
    )
    split = build_split(raw, items, cutoff)
    assert split.train.collect().is_empty()
    assert split.requests["anchor_item_id"].to_list() == [100]
    assert split.labels == {(1, 1, 10): {101}, (1, 1, None): {105}}
    assert split.already_messaged == {}


def test_ndcg_at_k_perfect() -> None:
    """A perfect ranking scores 1.0."""
    assert ndcg_at_k([101, 102], {101, 102}, k=10) == pytest.approx(1.0)


def test_ndcg_at_k_partial() -> None:
    """A relevant item at position 2 discounts to 1/log2(3)."""
    assert ndcg_at_k([100, 101], {101}, k=10) == pytest.approx(1 / math.log2(3))


def test_ndcg_at_k_respects_k() -> None:
    """The cutoff truncates the ranking before scoring."""
    assert ndcg_at_k([100, 101], {101}, k=1) == pytest.approx(0.0)


def test_ndcg_at_k_empty_relevant_raises() -> None:
    """An empty relevant set is the 0/0 case and raises."""
    with pytest.raises(ValueError, match="non-empty relevant set"):
        _ = ndcg_at_k([1], set())


def test_recall_at_k() -> None:
    """Recall counts relevant items in the top-k."""
    assert recall_at_k([101, 100], {101, 102}, k=100) == pytest.approx(0.5)
    assert recall_at_k([102, 101, 100], {101, 102}, k=100) == pytest.approx(1.0)


def test_recall_at_k_empty_relevant_raises() -> None:
    """An empty relevant set raises for recall too."""
    with pytest.raises(ValueError, match="non-empty relevant set"):
        _ = recall_at_k([1], set())


def test_build_pool(items: pl.LazyFrame) -> None:
    """The pool keeps the anchor's microcat/region and drops anchor + messaged."""
    items_df = items.collect()
    assert set(build_pool(100, items_df, {102})["item_id"].to_list()) == {101}
    assert 103 not in build_pool(100, items_df, set())["item_id"].to_list()


def test_build_pool_null_region(items: pl.LazyFrame) -> None:
    """A null-region anchor matches null-region items only."""
    assert set(build_pool(104, items.collect(), set())["item_id"].to_list()) == {105}


def test_build_pool_missing_anchor(items: pl.LazyFrame) -> None:
    """An anchor absent from the catalog yields an empty pool."""
    assert build_pool(999, items.collect(), set()).is_empty()


def test_rank_items() -> None:
    """Items are sorted by descending score and truncated to k."""
    pool = pl.DataFrame({"item_id": [101, 102]})
    scores = pl.Series("score", [5, 7])
    assert rank_items(pool, scores, 100) == [102, 101]
    assert rank_items(pool, scores, 1) == [102]


def test_write_answer(tmp_path: Path) -> None:
    """The checker format keeps at most ten unique IDs and writes empty rows."""
    path = tmp_path / "answer.csv"
    write_answer(
        ["r_1", "r_2", "r_3"], [[101, 101, 102], [], list(range(-1, -12, -1))], path
    )
    assert path.read_text(encoding="utf-8") == (
        "request_id,item_ids\nr_1,101 102\nr_2,\nr_3,-1 -2 -3 -4 -5 -6 -7 -8 -9 -10\n"
    )


class _DescendingIdScorer(BaseRecommender):
    """Deterministic scorer: each item's own id is its score (higher ranks first)."""

    def __init__(self) -> None:
        """Initialize observation slots for the validation tests."""
        self.snapshot_size_: int | None = None
        self.latest_history_ts_: int | None = None

    @override
    def fit(self, x: TrainingSnapshot, y: pl.Series | None = None) -> Self:
        """Record the training snapshot.

        Returns:
            This fitted scorer.
        """
        self.snapshot_size_ = x.interactions.collect().height
        self.latest_history_ts_ = None
        return self

    @override
    def predict(self, x: PredictionBatch) -> pl.Series:
        """Score each candidate by its ID after checking the feature boundary.

        Returns:
            One score per candidate row.
        """
        offset = cast(int, x.candidates["anchor_view_offset_us"][0])
        latest = cast(int | None, x.history.collect()["ts"].max())
        assert latest is None or latest < offset
        self.latest_history_ts_ = latest
        return x.candidates["item_id"]


def _e2e_inputs() -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Build the end-to-end validation fixture.

    Returns:
        A minimal catalog and interaction log.
    """
    items = clean_items(
        pl.DataFrame(
            {
                "item_id": [10, 11, 12],
                "microcat_id": [1, 1, 1],
                "location_id": [0, 0, 0],
                "region_id": [5, 5, 5],
            }
        ).lazy()
    )
    interactions = clean_interactions(
        pl.DataFrame(
            {
                "user_id": [1, 1, 2, 1, 1],
                "item_id": [10, 11, 10, 11, 12],
                "event_type": ["view", "first_text_message", "view", "view", "view"],
                "event_time_offset_us": [-26 * H, -20 * H, -27 * H, -40 * H, -42 * H],
            }
        ).lazy(),
        EVENT_TYPES,
    )
    return items, interactions


def test_run_validation() -> None:
    """The harness wires fit/predict/rank/metrics and skips empty-relevant requests."""
    items, interactions = _e2e_inputs()
    model = _DescendingIdScorer()
    split = build_split(interactions, items, T)

    result = run_validation(model, split)

    assert model.snapshot_size_ == 2
    assert model.latest_history_ts_ == -27 * H
    assert result.n_scored == 1
    assert result.n_skipped == 1
    # u1 anchor=10: pool {11,12}, ranked [12,11], relevant {11} -> 1/log2(3).
    assert result.ndcg == pytest.approx(1 / math.log2(3))
    assert result.recall == pytest.approx(1.0)

    short = run_validation(model, split, ndcg_k=1, recall_k=2)
    assert short.ndcg == pytest.approx(0)
    assert short.recall == pytest.approx(1)


def test_rolling_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fit fresh estimators on each snapshot and average the two scored folds."""
    items, interactions = _e2e_inputs()
    model = _DescendingIdScorer()
    snapshot_sizes: list[int] = []
    fit = _DescendingIdScorer.fit

    def record_fit(
        estimator: _DescendingIdScorer, x: TrainingSnapshot
    ) -> _DescendingIdScorer:
        assert estimator.snapshot_size_ is None
        fitted = fit(estimator, x)
        assert fitted.snapshot_size_ is not None
        snapshot_sizes.append(fitted.snapshot_size_)
        return fitted

    monkeypatch.setattr(_DescendingIdScorer, "fit", record_fit)
    result = run_validation_multi(model, interactions, items, [T, -40 * H, -3 * DAY_US])

    assert snapshot_sizes == [2, 0, 0]
    assert model.snapshot_size_ is None
    assert result.per_cutoff[-40 * H].ndcg == pytest.approx(1.0)
    assert result.per_cutoff[-3 * DAY_US].ndcg is None
    assert result.ndcg == pytest.approx((1 + 1 / math.log2(3)) / 2)
    assert result.recall == pytest.approx(1.0)


def test_candidate_quality_uses_full_relevant_set() -> None:
    """Oracle reranking cannot recover a relevant item beyond the shortlist."""
    items, interactions = _e2e_inputs()
    split = build_split(interactions, items, T)
    split.labels[1, 1, 5].add(99)
    result = run_validation(_DescendingIdScorer(), split, candidate_depths=[1, 2])

    assert result.candidate_quality[1].recall == 0
    assert result.candidate_quality[1].oracle_ndcg_at_10 == 0
    assert result.candidate_quality[2].recall == pytest.approx(0.5)
    assert result.candidate_quality[2].oracle_ndcg_at_10 == pytest.approx(
        1 / (1 + 1 / math.log2(3))
    )
    assert result.ndcg == pytest.approx(
        result.candidate_quality[2].oracle_ndcg_at_10 / math.log2(3)
    )


def test_rolling_validation_requires_cutoffs() -> None:
    """Reject an empty cutoff list before fitting a model."""
    model = _DescendingIdScorer()
    with pytest.raises(ValueError, match="requires at least one cutoff"):
        _ = run_validation_multi(model, pl.LazyFrame(), pl.LazyFrame(), [])
    assert model.snapshot_size_ is None


def test_popularity_window() -> None:
    """Count only in-window first messages, independent of candidate order."""
    history = pl.DataFrame(
        {
            "item_id": [11, 11, 11, 12, 12, 12],
            "ts": [-DAY_US - 1, -DAY_US, 0, 0, 0, -1],
            "event_type": ["first_text_message"] * 5 + ["view"],
        }
    ).lazy()
    items = pl.DataFrame({"item_id": [12, 13, 11]})
    model = PopularityRecommender(lookback_days=1).fit(
        TrainingSnapshot(history.limit(0), items)
    )
    model.prepare_history(history)
    for anchor, expected, ranking in (
        (-1, [0, 0, 2], [11, 12, 13]),
        (0, [0, 0, 1], [11, 12, 13]),
        (1, [2, 0, 1], [12, 11, 13]),
        (DAY_US, [2, 0, 1], [12, 11, 13]),
        (DAY_US + 1, [0, 0, 0], [11, 12, 13]),
        (1, [2, 0, 1], [12, 11, 13]),
    ):
        scores = model.predict(
            PredictionBatch(
                items.with_columns(anchor_view_offset_us=pl.lit(anchor)),
                history.filter(pl.col("ts") < anchor),
            )
        )
        assert scores.to_list() == expected
        assert rank_items(items, scores, 3) == ranking
        assert model.shortlist((1, 5), items, anchor, 3) == ranking
        assert model.shortlist((1, 5), items, anchor, 1) == ranking[:1]


@pytest.mark.parametrize(
    ("model_config", "expected_model"),
    [
        (
            (["model=popularity", "model.lookback_days=2"], "popularity-2d", True),
            {
                "_target_": "i2i_rec.popularity.PopularityRecommender",
                "lookback_days": 2,
            },
        ),
        (
            (["model=itemknn"], "itemknn-cosine", False),
            {"_target_": "i2i_rec.itemknn.ItemKNNRecommender"},
        ),
        (
            (["model=als"], "als-cosine", True),
            {
                "_target_": "i2i_rec.als.ALSRecommender",
                "factors": 16,
                "iterations": 8,
                "regularization": 0.1,
                "num_threads": 4,
            },
        ),
        (
            (["model=personalized"], "personalized-covisitation", True),
            {
                "_target_": "i2i_rec.personalized.PersonalizedRecommender",
                "history_weight": 0.5,
                "workers": 4,
            },
        ),
    ],
    ids=["popularity", "itemknn", "als", "personalized"],
)
def test_cli_tracks_validation_and_submission(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    model_config: tuple[list[str], str, bool],
    expected_model: dict[str, str | int | float],
) -> None:
    """Track main-only and extended exports without requiring unused inputs."""
    model_overrides, variant, include_extra = model_config
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'test.db'}")
    items, interactions = _e2e_inputs()
    items_path = tmp_path / "items.parquet"
    interactions_path = tmp_path / "interactions.parquet"
    items.sink_parquet(items_path)
    interactions.sink_parquet(interactions_path)
    requests_path = tmp_path / "requests.parquet"
    pl.DataFrame(
        {
            "request_id": ["r_later", "r_earlier"],
            "user_id": pl.Series([1, 2], dtype=pl.Int32),
            "anchor_item_id": pl.Series([10, 10], dtype=pl.Int32),
            "anchor_view_offset_us": [-H, -2 * H],
        }
    ).write_parquet(requests_path)
    extra_path = tmp_path / "requests_extra.parquet"

    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs")):
        cfg = compose(
            config_name="run",
            overrides=[
                *model_overrides,
                f"data.interim.items={items_path}",
                f"data.interim.interactions={interactions_path}",
                f"data.raw.requests={requests_path}",
                f"data.raw.requests_extra={extra_path}",
                "validation.days=[1,2]",
                "validation.candidate_depths=[10,20]",
            ],
        )
    validate(cfg)
    validation_id = capsys.readouterr().out.strip()
    client = MlflowClient()
    run = client.get_run(validation_id)
    assert run.data.tags["mlflow.runName"] == f"{variant} / val / d1-2"
    assert run.data.metrics == {
        "ndcg_at_10": 1.0,
        "recall_at_100": 1.0,
        f"cutoff_{-DAY_US}/ndcg_at_10": 1.0,
        f"cutoff_{-DAY_US}/recall_at_100": 1.0,
        f"cutoff_{-DAY_US}/n_scored": 1.0,
        f"cutoff_{-DAY_US}/n_skipped": 1.0,
        f"cutoff_{-DAY_US}/candidate_recall_at_10": 1.0,
        f"cutoff_{-DAY_US}/candidate_recall_at_20": 1.0,
        f"cutoff_{-DAY_US}/oracle_ndcg_at_10_from_10": 1.0,
        f"cutoff_{-DAY_US}/oracle_ndcg_at_10_from_20": 1.0,
        f"cutoff_{-2 * DAY_US}/n_scored": 0.0,
        f"cutoff_{-2 * DAY_US}/n_skipped": 0.0,
    }

    OmegaConf.update(cfg, "answers_dir", str(tmp_path / "answers"))
    OmegaConf.update(cfg, "validation_run_id", validation_id)
    OmegaConf.update(cfg, "run_label", "retry")
    if include_extra:
        pl.read_parquet(requests_path).reverse().write_parquet(extra_path)
        OmegaConf.update(cfg, "include_extra", True)
    validate(cfg)
    submission_id = capsys.readouterr().out.strip()
    assert submission_id != validation_id
    run = client.get_run(submission_id)
    assert run.data.tags["mlflow.runName"] == f"{variant} / export / T0 / retry"
    assert run.data.tags["validation_run_id"] == validation_id
    assert run.data.tags["model_class"] == expected_model["_target_"]
    assert len(run.data.tags["mlflow.source.git.commit"]) == 40
    _assert_export_files(
        tmp_path, submission_id, expected_model, include_extra=include_extra
    )


def _assert_export_files(
    tmp_path: Path,
    submission_id: str,
    expected_model: dict[str, str | int | float],
    *,
    include_extra: bool,
) -> None:
    expected_answers = {"answer.csv": "r_later,12\nr_earlier,11 12\n"}
    if include_extra:
        expected_answers["answer_extra.csv"] = "r_earlier,11 12\nr_later,12\n"
    assert {path.name for path in (tmp_path / "answers").iterdir()} == set(
        expected_answers
    )
    assert {
        info.path for info in mlflow.artifacts.list_artifacts(run_id=submission_id)
    } == {
        *expected_answers,
        "config.yaml",
        "inputs.json",
    }
    for name, rows in expected_answers.items():
        artifact = mlflow.artifacts.download_artifacts(
            run_id=submission_id, artifact_path=name
        )
        assert (
            Path(artifact).read_text(encoding="utf-8") == f"request_id,item_ids\n{rows}"
        )
    config = mlflow.artifacts.download_artifacts(
        run_id=submission_id, artifact_path="config.yaml"
    )
    assert OmegaConf.select(OmegaConf.load(config), "model") == expected_model
    inputs = mlflow.artifacts.download_artifacts(
        run_id=submission_id, artifact_path="inputs.json"
    )
    provenance = cast(
        "dict[str, dict[str, str]]", json.loads(Path(inputs).read_bytes())
    )
    assert ("requests_extra" in provenance) == include_extra
    requests_path = tmp_path / "requests.parquet"
    assert provenance["requests"] == {
        "path": str(requests_path),
        "sha256": sha256(requests_path.read_bytes()).hexdigest(),
    }


def test_write_answers(tmp_path: Path) -> None:
    """Export both request sets, including an absent anchor, in input order."""
    items, interactions = _e2e_inputs()
    requests = pl.DataFrame(
        {
            "request_id": ["r_1", "r_missing"],
            "user_id": pl.Series([1, 1], dtype=pl.Int32),
            "anchor_item_id": pl.Series([10, 999], dtype=pl.Int32),
            "anchor_view_offset_us": [-H, -H],
        }
    ).lazy()
    answer, answer_extra = write_answers(
        _DescendingIdScorer(),
        interactions,
        items,
        (requests.head(1), requests),
        tmp_path,
    )

    assert (answer, answer_extra) == (
        tmp_path / "answer.csv",
        tmp_path / "answer_extra.csv",
    )
    assert answer.read_text() == "request_id,item_ids\nr_1,12\n"
    assert answer_extra.read_text() == ("request_id,item_ids\nr_1,12\nr_missing,\n")
