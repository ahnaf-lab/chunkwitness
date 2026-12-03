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


def test_recall_at_k_rejects_non_positive_k():
    with pytest.raises(ValueError):
        recall_at_k({"a"}, ["a", "b"], k=0)


def test_recall_at_k_rejects_negative_k():
    # ranked_ids[:k] silently drops from the end for negative k in plain
    # Python slicing, which is not what a "top k" cutoff means; must reject.
    with pytest.raises(ValueError):
        recall_at_k({"a"}, ["a", "b"], k=-1)


def test_recall_at_k_full_hit_when_k_exceeds_list_length():
    assert recall_at_k({"a", "b"}, ["a", "b"], k=10) == 1.0


def test_mrr_uses_first_hit_rank():
    assert mrr({"b"}, ["a", "b", "c"]) == pytest.approx(0.5)


def test_mrr_is_zero_when_nothing_found():
    assert mrr({"z"}, ["a", "b", "c"]) == 0.0


def test_mrr_rejects_empty_gold_set():
    with pytest.raises(ValueError):
        mrr(set(), ["a", "b"])


def test_mrr_uses_earliest_of_several_gold_hits():
    # "a" and "c" are both gold; the reciprocal rank must come from whichever
    # ranks first ("a" at rank 1), not the last one found.
    assert mrr({"a", "c"}, ["a", "b", "c"]) == pytest.approx(1.0)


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


def test_ndcg_rejects_empty_grades():
    with pytest.raises(ValueError):
        ndcg_at_k({}, ["a", "b"], k=3)


def test_ndcg_rejects_non_positive_k():
    with pytest.raises(ValueError):
        ndcg_at_k({"a": 1}, ["a", "b"], k=0)


def test_ndcg_ties_in_grade_do_not_affect_score():
    # Two gold chunks with the same grade: either order realizes the same
    # gain at each rank as the ideal ranking, so nDCG is perfect regardless
    # of which tied chunk is listed ahead of the other.
    grades = {"a": 1, "b": 1}
    assert ndcg_at_k(grades, ["a", "b"], k=2) == pytest.approx(1.0)
    assert ndcg_at_k(grades, ["b", "a"], k=2) == pytest.approx(1.0)


def test_ndcg_at_k_one_only_scores_the_top_result():
    grades = {"a": 2, "b": 1}
    # k=1 truncates to a single slot: the ideal top slot always holds the
    # highest grade (2), so putting the lower-grade chunk there first can
    # only ever reach half that gain, regardless of what follows at rank 2.
    assert ndcg_at_k(grades, ["a", "b"], k=1) == pytest.approx(1.0)
    assert ndcg_at_k(grades, ["b", "a"], k=1) == pytest.approx(0.5)
