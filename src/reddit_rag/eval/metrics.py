"""Retrieval metrics: did search find the thread that answers the question?

Search returns CHUNKS, but the golden set names the expected THREAD, so we
score the thread ranking (search/pipeline.py: Retrieval.thread_ranking, where
a thread's position is where its best chunk appears). For each question:

    Recall@k     1 if the expected thread is in the top k threads, else 0
    RR           1 / its position (#1 -> 1.0, #2 -> 0.5, #4 -> 0.25), 0 if not found
    in_context   1 if any of its chunks is among the sources sent to the LLM

Averaged over all questions: Recall@k is "share of questions where we found
it", MRR (mean reciprocal rank) is "how high up, on average".
Pure functions, no database, so they're easy to test.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import mean

RECALL_KS = (1, 5, 10)


def rank_of(ranked: Sequence[str], expected: str) -> int | None:
    """1-based position of `expected`, or None if it isn't there."""
    try:
        return ranked.index(expected) + 1
    except ValueError:
        return None


def recall_at_k(rank: int | None, k: int) -> float:
    return 1.0 if rank is not None and rank <= k else 0.0


def reciprocal_rank(rank: int | None) -> float:
    return 1.0 / rank if rank is not None else 0.0


@dataclass(frozen=True)
class QuestionResult:
    question_id: str
    expected_thread: str
    rank: int | None  # position among retrieved threads; None = not retrieved at all
    in_context: bool  # one of its chunks was sent to the LLM


def score_question(
    question_id: str, expected_thread: str, ranked_threads: Sequence[str],
    context_threads: Iterable[str],
) -> QuestionResult:  # fmt: skip
    return QuestionResult(
        question_id=question_id,
        expected_thread=expected_thread,
        rank=rank_of(ranked_threads, expected_thread),
        in_context=expected_thread in set(context_threads),
    )


def summarize(results: Sequence[QuestionResult]) -> dict[str, float]:
    """Averages over all questions: recall@1/5/10, mrr, in_context, found (anywhere)."""
    if not results:
        raise ValueError("no results to summarize")
    summary = {f"recall@{k}": mean(recall_at_k(r.rank, k) for r in results) for k in RECALL_KS}
    summary["mrr"] = mean(reciprocal_rank(r.rank) for r in results)
    summary["in_context"] = mean(float(r.in_context) for r in results)
    summary["found"] = mean(float(r.rank is not None) for r in results)
    return {name: round(value, 4) for name, value in summary.items()}
