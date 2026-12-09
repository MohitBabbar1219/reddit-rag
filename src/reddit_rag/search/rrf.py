"""Merge rankings with Reciprocal Rank Fusion (RRF), and keep results varied.

Why RRF: BM25 scores (e.g. 14.2) and cosine similarities (e.g. 0.81) are on
different scales, so they can't be added. RRF ignores the scores and uses only
each chunk's RANK in each list:

    score(chunk) = sum over lists of  1 / (k + rank)        rank starts at 1

A chunk near the top of both lists beats one at the very top of only one.
Worked example from the design doc, k = 60:
    A: #2 in BM25, #5 in semantic  ->  1/62 + 1/65 = 0.0315
    B: #1 in BM25 only             ->  1/61        = 0.0164
k dampens the gap between ranks: with k = 60, #1 vs #2 matters little, while
being in a list at all matters a lot.

Weighted RRF (8.10): each list's contribution is multiplied by its weight,
    score(chunk) = sum over lists of  weight / (k + rank)
so a stronger search can lead. Weight 1 for every list is plain RRF.
"""

from collections import Counter
from collections.abc import Hashable, Mapping, Sequence


def rrf[ID: Hashable](
    rankings: Sequence[Sequence[ID]], k: int = 60, weights: Sequence[float] | None = None
) -> list[tuple[ID, float]]:
    """Fuse several ranked lists (best first) into one, with RRF scores, best first.

    Works for any number of lists (BM25 + semantic today; more later).
    `weights`: one per list (default all 1). A list with weight 0 is ignored.
    Ties keep the order in which chunks were first seen, so results are stable.
    """
    weights = [1.0] * len(rankings) if weights is None else list(weights)
    if len(weights) != len(rankings):
        raise ValueError(f"{len(rankings)} rankings but {len(weights)} weights")
    scores: dict[ID, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        if weight <= 0:
            continue
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    # sorted() is stable: equal scores stay in first-seen order
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def cap_per_thread[ID: Hashable](
    ranked: Sequence[ID], thread_of: Mapping[ID, str], max_per_thread: int
) -> list[ID]:
    """Keep ranking order, but at most `max_per_thread` chunks from any one thread.

    Without this, one thread whose title matches the query can fill all the
    answer slots with its own comments (seen in 7.1: 35 of BM25's top 50).
    The skipped chunks are dropped, which lets other threads move up.
    """
    taken: Counter[str] = Counter()
    kept = []
    for item in ranked:
        thread = thread_of[item]
        if taken[thread] < max_per_thread:
            taken[thread] += 1
            kept.append(item)
    return kept
