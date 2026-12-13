"""Point-in-time first-message counts for arbitrary item/time rows."""

from __future__ import annotations

import polars as pl

from i2i_rec.validation.split import DAY_US

_INVALID_LOOKBACK = "lookback_days must be a positive integer"


def lookback_us(lookback_days: int) -> int:
    """Convert a positive whole-day lookback to microseconds.

    Returns:
        The window length in microseconds.

    Raises:
        ValueError: If the lookback is not a positive integer.
    """
    if type(lookback_days) is not int or lookback_days <= 0:
        raise ValueError(_INVALID_LOOKBACK)
    return lookback_days * DAY_US


def build_popularity_index(interactions: pl.LazyFrame) -> pl.LazyFrame:
    """Build inclusive cumulative first-message counts per item and timestamp.

    Returns:
        Per-timestamp and cumulative counts, sorted by item and timestamp.
    """
    return (
        interactions.filter(pl.col("event_type") == "first_text_message")
        .group_by("item_id", pl.col("ts").cast(pl.Int64).alias("message_ts"))
        .agg(pl.len().cast(pl.Int64).alias("message_count"))
        .sort("item_id", "message_ts")
        .with_columns(cumulative=pl.col("message_count").cum_sum().over("item_id"))
    )


def add_popularity(
    rows: pl.LazyFrame,
    index: pl.LazyFrame,
    *,
    as_of_col: str,
    lookback_days: int,
) -> pl.LazyFrame:
    """Attach counts over ``[as_of - lookback, as_of)`` to item/time rows.

    Rows need ``item_id`` and a microsecond timestamp with the index's dtypes.
    Supply an index that includes all the observed history needed by the rows.
    The lookback must be a positive number of whole days.

    Returns:
        All rows sorted by item and as-of time, with a ``popularity_<N>d`` column.
    """
    window = lookback_us(lookback_days)

    index = index.select(
        "item_id",
        pl.col("message_ts").alias("_popularity_ts"),
        pl.col("cumulative").alias("_popularity_cumulative"),
    )
    before_window = index.rename(
        {
            "_popularity_ts": "_popularity_prior_ts",
            "_popularity_cumulative": "_popularity_prior",
        }
    )
    return (
        rows.sort("item_id", as_of_col)
        .with_columns(_popularity_start=pl.col(as_of_col) - window)
        .join_asof(
            index,
            by="item_id",
            left_on=as_of_col,
            right_on="_popularity_ts",
            allow_exact_matches=False,
            check_sortedness=False,
        )
        .join_asof(
            before_window,
            by="item_id",
            left_on="_popularity_start",
            right_on="_popularity_prior_ts",
            allow_exact_matches=False,
            check_sortedness=False,
        )
        .with_columns(
            (
                pl.col("_popularity_cumulative").fill_null(0)
                - pl.col("_popularity_prior").fill_null(0)
            ).alias(f"popularity_{lookback_days}d")
        )
        .drop(
            "_popularity_start",
            "_popularity_ts",
            "_popularity_prior_ts",
            "_popularity_cumulative",
            "_popularity_prior",
        )
    )
