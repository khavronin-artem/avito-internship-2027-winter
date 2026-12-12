"""Pure cleaning stages for the canonical data layer.

The canonical layer exposes two tables, both derived from the raw parquet and
free of any time or catalog filtering:

- ``interactions``: every event, including those whose item is absent from the
  catalog (orphan events are a signal for the user's history).
- ``items``: the candidate pool, attributes taken only from the catalog.

Filtering (``ts < cutoff``, ``(microcat_id, region_id)``) is applied downstream
by feature builders, never here.
"""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

InteractionSchema = tuple[str, str, str, str]


def clean_interactions(
    history: pl.LazyFrame,
    event_types: Sequence[str],
) -> pl.LazyFrame:
    """Normalize the interaction log to the canonical schema.

    Selects ``user_id, item_id, event_type, ts``, casts to ``Int32``/``Int32``/
    ``Enum``/``Int64``, and drops exact duplicates. All events are kept.

    Args:
        history: Raw interaction log from ``data/raw/history.parquet``.
        event_types: The fixed set of event types for the ``Enum`` dtype.

    Returns:
        A lazy frame with columns ``user_id, item_id, event_type, ts``.
    """
    return (
        history.select(
            pl.col("user_id").cast(pl.Int32),
            pl.col("item_id").cast(pl.Int32),
            pl.col("event_type").cast(pl.Enum(list(event_types))),
            pl.col("event_time_offset_us").cast(pl.Int64).alias("ts"),
        )
        # Dedup on the canonical columns; attributes can drift in events, so
        # two rows that differ only in event-side attributes are one event.
        .unique()
    )


def clean_items(catalog: pl.LazyFrame) -> pl.LazyFrame:
    """Normalize the catalog to the canonical candidate pool.

    Selects ``item_id, microcat_id, region_id, location_id`` and keeps a null
    ``region_id`` as-is (missing region is a valid, filterable value).

    Args:
        catalog: Raw catalog from ``data/raw/catalog.parquet``.

    Returns:
        A lazy frame with columns ``item_id, microcat_id, region_id,
        location_id``.
    """
    return catalog.select(
        pl.col("item_id").cast(pl.Int32),
        pl.col("microcat_id").cast(pl.Int32),
        pl.col("region_id").cast(pl.Int32),
        pl.col("location_id").cast(pl.Int32),
    )
