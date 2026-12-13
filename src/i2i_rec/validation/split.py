"""Three-window point-in-time split for local validation."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import cast

import polars as pl

HOUR_US = 3_600_000_000
DAY_US = 24 * HOUR_US
TRAIN_GAP_US = 6 * HOUR_US
_MIN_CUTOFF_US = -28 * DAY_US
_INVALID_WINDOW = "Validation windows must be positive and labels must fit in history"


@dataclass(frozen=True)
class Split:
    """One cutoff's snapshot, catalog-backed anchors and first-contact labels.

    Labels use ``(user_id, microcat_id, region_id)`` keys; the anchor itself is
    removed from the relevant set when scoring its request.
    """

    cutoff_us: int
    train: pl.LazyFrame
    requests: pl.DataFrame
    labels: dict[tuple[int, int, int | None], set[int]]
    already_messaged: dict[int, set[int]]
    history: pl.LazyFrame
    items: pl.LazyFrame


def contacts_by_user(messages: pl.LazyFrame) -> dict[int, set[int]]:
    """Index contact events by user.

    Returns:
        Distinct contacted item IDs for each user.
    """
    grouped = messages.group_by("user_id").agg(pl.col("item_id").unique()).collect()
    rows = cast("Iterator[tuple[int, list[int]]]", grouped.iter_rows())
    return {user: set(ids) for user, ids in rows}


def build_split(
    interactions: pl.LazyFrame,
    items: pl.LazyFrame,
    cutoff_us: int,
    *,
    request_window_us: int = TRAIN_GAP_US,
    label_window_us: int = DAY_US,
) -> Split:
    """Build a lazy training snapshot and collect requests and targets.

    Requests are real catalog views in ``(T - request_window, T]``. Labels use
    the first observed contact per user and item in ``(T, T + label_window]``.
    The already-messaged filter uses contacts strictly before ``T``.

    Returns:
        The split at the requested offset from collection, in microseconds.

    Raises:
        ValueError: If windows are nonpositive or labels fall outside history.
    """
    if min(
        request_window_us, label_window_us
    ) <= 0 or not _MIN_CUTOFF_US <= cutoff_us <= -max(DAY_US, label_window_us):
        raise ValueError(_INVALID_WINDOW)

    ts = pl.col("ts")
    start = cutoff_us - request_window_us
    label_end = cutoff_us + label_window_us
    catalog = items.select("item_id", "microcat_id", "region_id")
    requests = (
        interactions.filter(
            (pl.col("event_type") == "view") & (ts > start) & (ts <= cutoff_us)
        )
        .join(catalog, on="item_id", how="inner")
        .select(
            "user_id",
            pl.col("item_id").alias("anchor_item_id"),
            pl.col("ts").alias("anchor_view_offset_us"),
            "microcat_id",
            "region_id",
        )
        .collect()
    )
    users = requests.select("user_id").unique().lazy()
    first_messages = (
        interactions.filter(
            (pl.col("event_type") == "first_text_message") & (ts <= label_end)
        )
        .join(users, on="user_id", how="semi")
        .group_by("user_id", "item_id")
        .agg(ts.min())
        .collect()
        .lazy()
    )
    labels = (
        first_messages.filter(ts > cutoff_us)
        .join(catalog, on="item_id", how="inner")
        .group_by("user_id", "microcat_id", "region_id")
        .agg(pl.col("item_id"))
        .collect()
    )
    label_rows = cast(
        "Iterator[tuple[int, int, int | None, list[int]]]", labels.iter_rows()
    )
    return Split(
        cutoff_us=cutoff_us,
        train=interactions.filter(ts < start),
        requests=requests,
        labels={
            (user, microcat, region): set(ids)
            for user, microcat, region, ids in label_rows
        },
        already_messaged=contacts_by_user(first_messages.filter(ts < cutoff_us)),
        history=interactions.filter(ts < cutoff_us),
        items=items,
    )
