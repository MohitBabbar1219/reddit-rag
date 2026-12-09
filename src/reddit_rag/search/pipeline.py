"""The whole retrieval step in one call: question in, ranked sources out.

    BM25 top 50 ─┐                                   ┌─ (rerank off) ──────────────┐
                 ├─ RRF ─ cap per thread ─ top 50 ──┤                              ├─ top 8
    semantic 50 ─┘                                   └─ (rerank on) cross-encoder ─┘
        ▲
        └─ HyDE on: searches with a fake answer instead of the question (9.2)

Each hit keeps its rank and score from every step, so /search can show WHY a
chunk ranked where it did (found by both? only by keywords? moved by the reranker?).
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import UUID

import psycopg

from reddit_rag.config import get_settings
from reddit_rag.llm import Reply
from reddit_rag.search.bm25 import bm25_search
from reddit_rag.search.fetch import Source, fetch_sources, thread_ids
from reddit_rag.search.filters import NO_FILTERS, Filters
from reddit_rag.search.hyde import hypothetical_answer
from reddit_rag.search.rerank import Reranker, get_reranker
from reddit_rag.search.rrf import cap_per_thread, rrf
from reddit_rag.search.semantic import semantic_search

# (text, filters, k, as_document=False) -> [(chunk ID, similarity)], best first
SemanticSearch = Callable[..., list[tuple[UUID, float]]]
HydeWriter = Callable[[str], Reply]


@dataclass(frozen=True)
class Hit:
    source: Source
    rank: int  # final position, from 1
    rrf_rank: int  # position after RRF and the per-thread cap, before reranking
    rrf_score: float
    bm25_rank: int | None  # None = not in BM25's top 50
    bm25_score: float | None
    semantic_rank: int | None  # None = not in semantic's top 50
    semantic_score: float | None
    rerank_score: float | None = None  # None = reranker off


@dataclass(frozen=True)
class Retrieval:
    query: str
    hits: list[Hit]
    candidates: int  # distinct chunks found by either search, before the cut
    # Every thread found by either search, best first (by its best chunk's RRF rank).
    # Longer than `hits`, so evals can measure Recall@10 even though only 8 chunks are kept.
    thread_ranking: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    # HyDE (9.2): the fake answer semantic search used, or None if HyDE was off.
    # If writing it failed, search fell back to the question and hyde_error says why.
    hyde_text: str | None = None
    hyde_error: str | None = None
    hyde_cost_usd: float = 0.0
    reranked: bool = False

    @property
    def sources(self) -> list[Source]:
        return [hit.source for hit in self.hits]


def ranks(results: list[tuple[UUID, float]]) -> dict[UUID, tuple[int, float]]:
    """chunk ID -> (rank from 1, score)"""
    return {chunk_id: (n, score) for n, (chunk_id, score) in enumerate(results, start=1)}


def retrieve(
    conn: psycopg.Connection,
    query: str,
    filters: Filters = NO_FILTERS,
    top_k: int | None = None,
    *,
    hyde: bool | None = None,
    rerank: bool | None = None,
    semantic: SemanticSearch = semantic_search,
    write_hyde: HydeWriter = hypothetical_answer,
    reranker: Reranker | None = None,
) -> Retrieval:
    """Hybrid search for `query`.

    `hyde`: search semantically with a fake answer instead of the question
    (None = the HYDE_ENABLED setting). BM25 always uses the question: exact
    words the user typed shouldn't be swapped for invented ones.
    `rerank`: re-order the top RERANK_TOP_N candidates with the cross-encoder
    (None = the RERANK_ENABLED setting). The per-thread cap is applied BEFORE the
    cut to RERANK_TOP_N, so the reranker sees up to 50 chunks from many threads
    rather than 50 from a few.
    `semantic` / `write_hyde` / `reranker` are swappable so tests can fake them.
    """
    settings = get_settings()
    top_k = top_k or settings.final_top_k
    use_hyde = settings.hyde_enabled if hyde is None else hyde
    use_rerank = settings.rerank_enabled if rerank is None else rerank
    timings: dict[str, float] = {}

    def timed(name, fn, *args, **kwargs):
        started = time.perf_counter()
        result = fn(*args, **kwargs)
        timings[name] = round((time.perf_counter() - started) * 1000, 1)
        return result

    if settings.bm25_weight == settings.semantic_weight == 0:
        raise ValueError("BM25_WEIGHT and SEMANTIC_WEIGHT can't both be 0")
    # A search with weight 0 isn't run at all (saves the API call for API embedders)
    bm25 = (
        timed("bm25", bm25_search, conn, query, filters, settings.bm25_top_k, settings.bm25_field)
        if settings.bm25_weight > 0
        else []
    )
    hyde_text = hyde_error = None
    hyde_cost = 0.0
    if use_hyde and settings.semantic_weight > 0:
        try:
            reply = timed("hyde", write_hyde, query)
            hyde_text, hyde_cost = reply.text, reply.cost_usd or 0.0
        except Exception as e:  # LLM down or broken: search with the question instead
            hyde_error = f"{type(e).__name__}: {e}"[:300]

    if settings.semantic_weight == 0:
        vectors = []
    elif hyde_text:
        vectors = timed(
            "semantic", semantic, hyde_text, filters, settings.semantic_top_k, as_document=True
        )
    else:
        vectors = timed("semantic", semantic, query, filters, settings.semantic_top_k)

    fused = dict(
        rrf(
            [[i for i, _ in bm25], [i for i, _ in vectors]],
            k=settings.rrf_k,
            weights=[settings.bm25_weight, settings.semantic_weight],
        )
    )
    threads = timed("thread_ids", thread_ids, conn, list(fused))
    # (a chunk deleted since Qdrant was synced has no thread: skip it)
    capped = cap_per_thread(
        [c for c in fused if c in threads], threads, settings.max_chunks_per_thread
    )
    rrf_ranks = {c: n for n, c in enumerate(capped, start=1)}

    rerank_scores: dict[UUID, float] = {}
    if use_rerank and capped:
        pool = timed("fetch", fetch_sources, conn, capped[: settings.rerank_top_n])
        model = reranker or get_reranker()
        scores = timed("rerank", model.scores, query, [s.text for s in pool])
        rerank_scores = {s.chunk_id: score for s, score in zip(pool, scores, strict=True)}
        # sorted() is stable: equal scores keep their RRF order
        sources = sorted(pool, key=lambda s: rerank_scores[s.chunk_id], reverse=True)[:top_k]
        order = sorted(rerank_scores, key=rerank_scores.__getitem__, reverse=True)
        # Threads: reranked pool first, then the rest in RRF order (for Recall@10 in evals)
        ranked_chunks = order + [c for c in fused if c in threads and c not in rerank_scores]
    else:
        sources = timed("fetch", fetch_sources, conn, capped[:top_k])
        ranked_chunks = [c for c in fused if c in threads]

    bm25_ranks, semantic_ranks = ranks(bm25), ranks(vectors)
    hits = []
    for source in sources:  # fetch may skip an ID, so number what we actually have
        b = bm25_ranks.get(source.chunk_id)
        s = semantic_ranks.get(source.chunk_id)
        hits.append(
            Hit(
                source=source,
                rank=len(hits) + 1,
                rrf_rank=rrf_ranks[source.chunk_id],
                rrf_score=fused[source.chunk_id],
                bm25_rank=b[0] if b else None,
                bm25_score=b[1] if b else None,
                semantic_rank=s[0] if s else None,
                semantic_score=s[1] if s else None,
                rerank_score=rerank_scores.get(source.chunk_id),
            )
        )
    ranking = list(dict.fromkeys(threads[c] for c in ranked_chunks))
    return Retrieval(
        query=query, hits=hits, candidates=len(fused), thread_ranking=ranking,
        timings_ms=timings, hyde_text=hyde_text, hyde_error=hyde_error, hyde_cost_usd=hyde_cost,
        reranked=bool(rerank_scores),
    )  # fmt: skip
