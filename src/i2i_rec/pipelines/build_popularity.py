"""Materialize the seven-day popularity feature for canonical interactions."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import polars as pl
from omegaconf import DictConfig

from i2i_rec.config import DataConfig, read_section
from i2i_rec.data.io import PROJECT_ROOT, data_path
from i2i_rec.popularity_features import add_popularity, build_popularity_index

_SHARD_COUNT = 32
_LOOKBACK_DAYS = 7


def write_interaction_popularity(interactions: pl.LazyFrame, output: Path) -> None:
    """Save one feature row per canonical interaction, atomically replacing output."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        staging_path = Path(staging)
        source = staging_path / "interactions"
        interactions.sink_parquet(
            pl.PartitionBy(
                source,
                key=(pl.col("item_id") % _SHARD_COUNT).alias("shard"),
                include_key=False,
            ),
            mkdir=True,
        )
        parts = []
        # Keep each item's history together and sort one shard at a time.
        for shard in sorted(source.glob("shard=*")):
            rows = pl.scan_parquet(shard / "*.parquet", hive_partitioning=False)
            index = build_popularity_index(rows).collect(engine="streaming").lazy()
            part = staging_path / f"{shard.name}.parquet"
            add_popularity(
                rows, index, as_of_col="ts", lookback_days=_LOOKBACK_DAYS
            ).sink_parquet(part)
            parts.append(part)

        staged_output = staging_path / "result.parquet"
        if len(parts) > 0:
            pl.scan_parquet(parts, hive_partitioning=False).sink_parquet(staged_output)
        else:
            add_popularity(
                interactions,
                build_popularity_index(interactions),
                as_of_col="ts",
                lookback_days=_LOOKBACK_DAYS,
            ).sink_parquet(staged_output)
        _ = staged_output.replace(output)


@hydra.main(config_path=str(PROJECT_ROOT / "configs"), config_name="run")
def main(cfg: DictConfig) -> None:
    """Build the optional per-interaction feature from the configured input."""
    data = read_section(cfg, "data", DataConfig)
    interactions = pl.scan_parquet(data_path(data.interim.interactions))
    write_interaction_popularity(
        interactions, data_path("data/processed/interaction_popularity.parquet")
    )


if __name__ == "__main__":
    main()
