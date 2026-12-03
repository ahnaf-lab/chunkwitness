"""Retrieval quality metrics: recall@k, MRR, and nDCG@k."""

import math


def recall_at_k(gold_ids: set[str], ranked_ids: list[str], k: int) -> float:
    """Fraction of gold chunk ids that appear in the top k ranked results."""
    if not gold_ids:
        raise ValueError("gold_ids must not be empty")
    if k < 1:
        raise ValueError(f"k must be a positive integer, got {k}")
    top_k = set(ranked_ids[:k])
    return len(gold_ids & top_k) / len(gold_ids)


def mrr(gold_ids: set[str], ranked_ids: list[str]) -> float:
    """Reciprocal rank of the first gold chunk found, or 0 if none appear."""
    if not gold_ids:
        raise ValueError("gold_ids must not be empty")
    rank = first_hit_rank(gold_ids, ranked_ids)
    return 1.0 / rank if rank is not None else 0.0


def ndcg_at_k(grades: dict[str, int], ranked_ids: list[str], k: int) -> float:
    """Normalized discounted cumulative gain of the top k ranked results."""
    if not grades:
        raise ValueError("grades must not be empty")
    if k < 1:
        raise ValueError(f"k must be a positive integer, got {k}")

    dcg = sum(
        grades[chunk_id] / math.log2(i + 1)
        for i, chunk_id in enumerate(ranked_ids[:k], start=1)
        if grades.get(chunk_id)
    )
    ideal_grades = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal_grades, start=1) if g)
    return dcg / idcg if idcg else 0.0


def first_hit_rank(gold_ids: set[str], ranked_ids: list[str]) -> int | None:
    """1-based rank of the first gold chunk id in `ranked_ids`, or None."""
    for rank, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id in gold_ids:
            return rank
    return None
