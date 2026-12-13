"""Rank items by point-in-time cosine similarity over their users."""

from math import sqrt
from typing import override

from i2i_rec.covisitation import CovisitationRecommender


def _cosine(shared: int, anchor_count: int, item_count: int) -> float:
    return shared / sqrt(anchor_count * item_count)


class ItemKNNRecommender(CovisitationRecommender):
    """Score cosine over the binary user–item history before each anchor."""

    @staticmethod
    @override
    def _similarity(shared: int, anchor_count: int, item_count: int) -> float:
        return _cosine(shared, anchor_count, item_count)
