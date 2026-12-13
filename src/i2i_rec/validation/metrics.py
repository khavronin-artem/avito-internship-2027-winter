"""Ranking metrics for the unified validation harness.

NDCG@k and Recall@k use binary relevance (an item is either in the relevant set
``R_q`` or not), matching ``docs/problem-statement.md``:

- ``NDCG@k = DCG@k / IDCG@k`` with ``DCG@k = sum_i rel_i / log2(i + 1)`` and
  ``IDCG@k = sum_{i=1}^{min(k, |R_q|)} 1 / log2(i + 1)``;
- ``Recall@k = |ranked[:k] ∩ R_q| / |R_q|``.

Both functions raise :class:`ValueError` on an empty relevant set (the ``0/0``
case); the harness skips such requests instead of scoring them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

K_NDCG = 10
K_RECALL = 100
_INVALID_METRIC_INPUT = "Expected a non-empty relevant set and a positive k"


def ndcg_at_k(
    ranked: Sequence[int],
    relevant: set[int] | frozenset[int],
    k: int = K_NDCG,
) -> float:
    """Return NDCG@k for one request, normalized by the ideal ranking.

    Args:
        ranked: Distinct item ids in ranked order (most relevant first).
        relevant: The relevant item ids ``R_q`` (must be non-empty).
        k: Number of top positions to consider.

    Returns:
        NDCG@k in ``[0, 1]``.

    Raises:
        ValueError: If ``relevant`` is empty or ``k`` is not positive.
    """
    if len(relevant) == 0 or k <= 0:
        raise ValueError(_INVALID_METRIC_INPUT)
    dcg = sum(
        1.0 / math.log2(i + 1)
        for i, item in enumerate(ranked[:k], start=1)
        if item in relevant
    )
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / idcg


def recall_at_k(
    ranked: Sequence[int],
    relevant: set[int] | frozenset[int],
    k: int = K_RECALL,
) -> float:
    """Return Recall@k for one request.

    Args:
        ranked: Distinct item ids in ranked order (most relevant first).
        relevant: The relevant item ids ``R_q`` (must be non-empty).
        k: Number of top positions to consider.

    Returns:
        Recall@k in ``[0, 1]``.

    Raises:
        ValueError: If ``relevant`` is empty or ``k`` is not positive.
    """
    if len(relevant) == 0 or k <= 0:
        raise ValueError(_INVALID_METRIC_INPUT)
    return len(relevant.intersection(ranked[:k])) / len(relevant)
