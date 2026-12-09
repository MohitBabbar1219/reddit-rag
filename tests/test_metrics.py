"""Tests for eval/metrics.py on tiny hand-made rankings."""

import pytest

from reddit_rag.eval.metrics import (
    QuestionResult,
    rank_of,
    recall_at_k,
    reciprocal_rank,
    score_question,
    summarize,
)


def test_rank_of():
    assert rank_of(["a", "b", "c"], "a") == 1
    assert rank_of(["a", "b", "c"], "c") == 3
    assert rank_of(["a", "b"], "z") is None
    assert rank_of([], "a") is None


@pytest.mark.parametrize(
    "rank, k, expected",
    [(1, 1, 1.0), (2, 1, 0.0), (5, 5, 1.0), (6, 5, 0.0), (10, 10, 1.0), (None, 10, 0.0)],
)
def test_recall_at_k(rank, k, expected):
    assert recall_at_k(rank, k) == expected


@pytest.mark.parametrize("rank, expected", [(1, 1.0), (2, 0.5), (4, 0.25), (None, 0.0)])
def test_reciprocal_rank(rank, expected):
    assert reciprocal_rank(rank) == expected


def test_score_question():
    result = score_question("q1", "t2", ranked_threads=["t1", "t2", "t3"], context_threads=["t1"])
    assert (result.rank, result.in_context) == (2, False)
    result = score_question("q1", "t2", ["t1", "t2"], context_threads=["t2", "t2"])
    assert result.in_context is True


def test_summarize_worked_example():
    # 4 questions: found at #1, #3, #12, and not at all
    results = [
        QuestionResult("q1", "t", rank=1, in_context=True),
        QuestionResult("q2", "t", rank=3, in_context=True),
        QuestionResult("q3", "t", rank=12, in_context=False),
        QuestionResult("q4", "t", rank=None, in_context=False),
    ]
    assert summarize(results) == {
        "recall@1": 0.25,  # only q1
        "recall@5": 0.5,  # q1, q2
        "recall@10": 0.5,  # q3 is at #12: just outside
        "mrr": round((1 + 1 / 3 + 1 / 12 + 0) / 4, 4),  # 0.3542
        "in_context": 0.5,
        "found": 0.75,  # q4 was never retrieved
    }


def test_summarize_needs_results():
    with pytest.raises(ValueError):
        summarize([])
