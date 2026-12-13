"""Build the canonical data layer: raw -> clean -> interim parquet."""

from __future__ import annotations

import hydra
import polars as pl
from omegaconf import DictConfig

from i2i_rec.config import DataConfig, read_section
from i2i_rec.data import clean
from i2i_rec.data.io import PROJECT_ROOT, data_path


@hydra.main(config_path=str(PROJECT_ROOT / "configs"), config_name="run")
def main(cfg: DictConfig) -> None:
    """Run the data build: read raw, clean, write interim parquet."""
    data = read_section(cfg, "data", DataConfig)
    interactions = clean.clean_interactions(
        pl.scan_parquet(data_path(data.raw.history)),
        data.event_types,
    )
    items = clean.clean_items(pl.scan_parquet(data_path(data.raw.catalog)))
    interactions.sink_parquet(data_path(data.interim.interactions))
    items.sink_parquet(data_path(data.interim.items))


if __name__ == "__main__":
    main()
