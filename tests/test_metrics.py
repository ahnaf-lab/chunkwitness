import math

import pytest

from chunkwitness.metrics import first_hit_rank, mrr, ndcg_at_k, recall_at_k


def test_recall_at_k_partial_hit():
    gold = {"a", "b"}
    ranked = ["x", "a", "y"]
    assert recall_at_k(gold, ranked, k=3) == 0.5


def test_recall_at_k_ignores_hits_beyond_cutoff():
    gold = {"a"}
    ranked = ["x", "y", "a"]
    assert recall_at_k(gold, ranked, k=2) == 0.0


def test_recall_at_k_rejects_empty_gold_set():
    with pytest.raises(ValueError):
        recall_at_k(set(), ["a"], k=3)


def test_mrr_uses_first_hit_rank():
    assert mrr({"b"}, ["a", "b", "c"]) == pytest.approx(0.5)


def test_mrr_is_zero_when_nothing_found():
    assert mrr({"z"}, ["a", "b", "c"]) == 0.0


def test_first_hit_rank_returns_none_when_absent():
    assert first_hit_rank({"z"}, ["a", "b"]) is None


def test_ndcg_perfect_ranking_is_one():
    grades = {"a": 2, "b": 1}
    assert ndcg_at_k(grades, ["a", "b", "c"], k=3) == pytest.approx(1.0)


def test_ndcg_penalizes_wrong_order():
    grades = {"a": 2, "b": 1}
    perfect = ndcg_at_k(grades, ["a", "b"], k=2)
    swapped = ndcg_at_k(grades, ["b", "a"], k=2)
    assert swapped < perfect


def test_ndcg_matches_hand_computed_value():
    grades = {"a": 2, "b": 1}
    ranked = ["a", "c", "b"]
    dcg = 2 / math.log2(2) + 1 / math.log2(4)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(grades, ranked, k=3) == pytest.approx(dcg / idcg)
