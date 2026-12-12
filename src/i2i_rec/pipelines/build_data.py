"""Build the canonical data layer: raw -> clean -> interim parquet."""

from __future__ import annotations

from i2i_rec.data import clean, io


def main() -> None:
    """Run the data build: read raw, clean, write interim parquet."""
    cfg = io.load_config()
    interactions = clean.clean_interactions(
        io.read_history(cfg),
        cfg.event_types,  # pyrefly: ignore[explicit-any-use]
    )
    items = clean.clean_items(io.read_catalog(cfg))
    io.write_interactions(interactions, cfg)
    io.write_items(items, cfg)


if __name__ == "__main__":
    main()
