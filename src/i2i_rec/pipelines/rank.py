"""Shared candidate pool, ranking and answer-file utilities.

Pool constraints are common to every model (ADR-0002 §3): candidates are active
items in the anchor's ``(microcat_id, region_id)``, excluding the anchor itself
and items the user already messaged. Models never re-implement this.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import cast

import polars as pl

MAX_RECOMMENDATIONS = 10
_INVALID_SCORE_COUNT = "Expected one score per candidate"


def excluded_items(anchor_item_id: int, already_messaged: set[int]) -> set[int]:
    """Return the item IDs excluded from the request's catalog shard."""
    return already_messaged | {anchor_item_id}


def build_pool(
    anchor_item_id: int,
    items: pl.DataFrame,
    already_messaged: set[int],
) -> pl.DataFrame:
    """Return the candidate items for one anchor.

    Args:
        anchor_item_id: The anchor the recommendations are built for.
        items: Active catalog items (``item_id, microcat_id, region_id, ...``).
        already_messaged: Item ids the user already messaged (excluded).

    Returns:
        Items in the anchor's microcat and region, minus the anchor and
        already-messaged items. Empty if the anchor is absent from the catalog.
    """
    anchor = items.filter(pl.col("item_id") == anchor_item_id)
    if anchor.is_empty():
        return items.clear()
    microcat = cast(int, anchor["microcat_id"][0])
    region = cast(int | None, anchor["region_id"][0])
    return items.filter(
        pl.col("microcat_id") == microcat,
        pl.col("region_id").eq_missing(region),
        ~pl.col("item_id").is_in(
            list(excluded_items(anchor_item_id, already_messaged))
        ),
    )


def rank_items(pool: pl.DataFrame, scores: pl.Series, k: int) -> list[int]:
    """Sort ``pool`` by ``scores`` descending and return the top-``k`` item ids.

    Args:
        pool: Candidate items (same schema as ``items``).
        scores: One score per ``pool`` row, in the same order.
        k: Maximum number of item ids to return.

    Returns:
        The top-``k`` item ids, most relevant first.

    Raises:
        ValueError: If the score count differs from the candidate count.
    """
    if len(scores) != pool.height:
        raise ValueError(_INVALID_SCORE_COUNT)
    return (
        pool.with_columns(score=scores)
        .sort("score", "item_id", descending=[True, False], nulls_last=True)
        .unique("item_id", keep="first", maintain_order=True)
        .head(k)
        .get_column("item_id")
        .to_list()
    )


def write_answer(
    request_ids: Iterable[str],
    item_lists: Iterable[Sequence[int]],
    path: Path,
) -> None:
    """Write an answer file in the checker format.

    First line ``request_id,item_ids``; one row per request with up to 10
    space-separated item ids, most relevant first. An empty list renders as
    ``request_id,``.

    Args:
        request_ids: One request id per row, in output order.
        item_lists: Ranked item ids per request, most relevant first.
        path: Destination file path.
    """
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerows([("request_id", "item_ids")])
        writer.writerows(
            (
                request_id,
                " ".join(
                    str(item)
                    for item in list(dict.fromkeys(items))[:MAX_RECOMMENDATIONS]
                ),
            )
            for request_id, items in zip(request_ids, item_lists, strict=True)
        )
