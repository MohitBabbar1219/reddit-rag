"""Tests for search/rrf.py: pure functions, no database."""

import pytest

from reddit_rag.search.rrf import cap_per_thread, rrf


def test_design_doc_example():
    # A: #2 in BM25, #5 in semantic. B: #1 in BM25 only.
    bm25 = ["B", "A", "x1", "x2"]
    semantic = ["s1", "s2", "s3", "s4", "A"]
    scores = dict(rrf([bm25, semantic], k=60))
    assert scores["A"] == pytest.approx(1 / 62 + 1 / 65)
    assert round(scores["A"], 4) == 0.0315
    assert round(scores["B"], 4) == 0.0164
    assert scores["A"] > scores["B"]  # top-ish in both beats top in one


def test_best_first_and_every_item_once():
    fused = rrf([["a", "b", "c"], ["c", "d"]])
    ids = [i for i, _ in fused]
    assert sorted(ids) == ["a", "b", "c", "d"]
    assert [s for _, s in fused] == sorted((s for _, s in fused), reverse=True)
    assert ids[0] == "c"  # only one in both lists


def test_ties_keep_first_seen_order():
    # "a" and "x" are both #1 in one list: equal scores
    assert [i for i, _ in rrf([["a"], ["x"]])] == ["a", "x"]


def test_smaller_k_makes_rank_gaps_matter_more():
    def ratio(k):  # how much #1 beats #2 in a single list
        scores = dict(rrf([["a", "b"]], k=k))
        return scores["a"] / scores["b"]

    assert ratio(1) == pytest.approx(1.5)  # (1/2) / (1/3)
    assert ratio(60) == pytest.approx(62 / 61)  # barely different


def test_empty_and_single_list():
    assert rrf([]) == []
    assert rrf([[], []]) == []
    assert [i for i, _ in rrf([["a", "b"]])] == ["a", "b"]


def test_cap_per_thread_keeps_order_and_lets_others_up():
    ranked = ["t1a", "t1b", "t1c", "t1d", "t2a", "t1e", "t3a"]
    thread_of = {c: c[:2] for c in ranked}
    assert cap_per_thread(ranked, thread_of, 2) == ["t1a", "t1b", "t2a", "t3a"]


def test_cap_larger_than_any_thread_changes_nothing():
    ranked = ["t1a", "t2a", "t1b"]
    assert cap_per_thread(ranked, {c: c[:2] for c in ranked}, 5) == ranked


def test_weights_let_one_list_lead():
    bm25, semantic = ["A", "B"], ["B", "A"]
    assert [i for i, _ in rrf([bm25, semantic])] == ["A", "B"]  # tie: first seen wins
    assert [i for i, _ in rrf([bm25, semantic], weights=[1, 2])] == ["B", "A"]
    scores = dict(rrf([bm25, semantic], k=60, weights=[1, 2]))
    assert scores["B"] == pytest.approx(1 / 62 + 2 / 61)


def test_zero_weight_ignores_a_list():
    assert rrf([["A"], ["B"]], weights=[0, 1]) == [("B", pytest.approx(1 / 61))]


def test_weights_must_match_lists():
    with pytest.raises(ValueError):
        rrf([["A"], ["B"]], weights=[1])
