"""The FastAPI app. Run locally with:

uv run uvicorn reddit_rag.api.main:app --reload

Then try the endpoints at http://localhost:8000/docs
"""

import time

import openai
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from reddit_rag.answer import generate_answer, is_refusal
from reddit_rag.api.schemas import (
    AskRequest,
    AskResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
    SourceOut,
    Usage,
)
from reddit_rag.citations import resolve_citations
from reddit_rag.db import postgres, qdrant
from reddit_rag.llm import LLMError, LLMNotConfigured
from reddit_rag.search import pipeline
from reddit_rag.search.fetch import Source

app = FastAPI(title="Reddit RAG")


@app.get("/health")
def health() -> JSONResponse:
    """Check that both databases are reachable.

    200 if everything is up, 503 (Service Unavailable) if anything is down,
    with the error for each failing part so it's easy to debug.
    """
    checks = {"postgres": postgres.ping, "qdrant": qdrant.ping}
    results: dict[str, str] = {}

    for name, ping in checks.items():
        try:
            ping()
            results[name] = "ok"
        except Exception as e:  # any failure means "not healthy"
            results[name] = f"error: {e}"

    healthy = all(v == "ok" for v in results.values())
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={"status": "ok" if healthy else "error", **results},
    )


def source_out(number: int, source: Source) -> dict:
    return {
        "number": number, "url": source.url, "subreddit": source.subreddit,
        "thread_title": source.thread_title, "chunk_type": source.chunk_type,
        "score": source.score, "created_utc": source.created_utc, "text": source.text,
    }  # fmt: skip


def run_retrieval(request: SearchRequest) -> pipeline.Retrieval:
    with postgres.connect() as conn:
        return pipeline.retrieve(
            conn, request.query, request.filters(), request.top_k,
            hyde=request.hyde, rerank=request.rerank,
        )  # fmt: skip


@app.post("/search")
def search(request: SearchRequest) -> SearchResponse:
    """Hybrid search only (no answer LLM). Shows each chunk's rank in BM25 and semantic
    search and its RRF score, to debug why something did or didn't come up. With
    HyDE on, `hyde_text` is the fake answer semantic search used."""
    result = run_retrieval(request)
    return SearchResponse(
        query=result.query,
        candidates=result.candidates,
        hits=[
            SearchHit(
                **source_out(hit.rank, hit.source),
                rrf_rank=hit.rrf_rank,
                rrf_score=hit.rrf_score,
                bm25_rank=hit.bm25_rank,
                bm25_score=hit.bm25_score,
                semantic_rank=hit.semantic_rank,
                semantic_score=hit.semantic_score,
                rerank_score=hit.rerank_score,
            )  # fmt: skip
            for hit in result.hits
        ],
        timings_ms=result.timings_ms,
        hyde_text=result.hyde_text,
        hyde_error=result.hyde_error,
        reranked=result.reranked,
    )


@app.post("/ask")
def ask(request: AskRequest) -> AskResponse:
    """Answer a question from Reddit, citing sources as [n]."""
    result = run_retrieval(request)
    sources = result.sources

    started = time.perf_counter()
    try:
        reply = generate_answer(request.query, sources)
    except LLMNotConfigured as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except (openai.APIError, LLMError) as e:  # the SDK already retried; nothing more to do
        raise HTTPException(status_code=502, detail=f"LLM call failed: {e}") from e
    timings = {**result.timings_ms, "llm": round((time.perf_counter() - started) * 1000, 1)}

    cited = resolve_citations(reply.text, sources)
    return AskResponse(
        answer=cited.text,
        refused=is_refusal(cited.text),
        cited=[c.number for c in cited.citations],
        invalid_citations=cited.invalid,
        sources=[SourceOut(**source_out(n, s)) for n, s in enumerate(sources, start=1)],
        usage=Usage(
            model=reply.model,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            cost_usd=(reply.cost_usd or 0.0) + result.hyde_cost_usd
            if reply.cost_usd is not None or result.hyde_cost_usd
            else None,
        ),  # fmt: skip
        timings_ms=timings,
    )
