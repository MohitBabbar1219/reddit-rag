"""Tests for POST /search and POST /ask. Retrieval and the LLM are faked,
so these test the API layer: validation, response shape, error codes."""

import uuid
from datetime import UTC, datetime

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

import reddit_rag.api.main as api
from reddit_rag.answer import NOT_ENOUGH_INFO
from reddit_rag.llm import LLMNotConfigured, Reply
from reddit_rag.search.fetch import Source
from reddit_rag.search.pipeline import Hit, Retrieval

client = TestClient(api.app)


def source(n):
    return Source(
        chunk_id=uuid.uuid4(), thread_id=f"p{n}", comment_id=f"c{n}", chunk_type="comment",
        part=0, text=f"text {n}", subreddit="developersindia", thread_title=f"Thread {n}",
        flair=None, score=n, created_utc=datetime(2026, 10, 1, tzinfo=UTC),
        url=f"https://www.reddit.com/r/developersIndia/comments/p{n}/_/c{n}/",
    )  # fmt: skip


def retrieval(n=3):
    hits = [
        Hit(source=source(i), rank=i, rrf_rank=i, rrf_score=1 / (60 + i), bm25_rank=i,
            bm25_score=10.0 - i, semantic_rank=None, semantic_score=None)
        for i in range(1, n + 1)
    ]  # fmt: skip
    return Retrieval(query="q", hits=hits, candidates=40, timings_ms={"bm25": 5.0})


@pytest.fixture
def fake(monkeypatch):
    """Fake retrieval + LLM. Returns a dict to set the LLM's reply and see requests."""
    state = {"answer": "Yes [1]. Also [2, 9].", "requests": [], "hits": 3}

    def fake_retrieval(request):
        state["requests"].append(request)
        return retrieval(state["hits"])

    def fake_answer(question, sources):
        if isinstance(state["answer"], Exception):
            raise state["answer"]
        return Reply(state["answer"], "z-ai/glm-5.4", 1500, 80, 0.003, 2.0)

    monkeypatch.setattr(api, "run_retrieval", fake_retrieval)
    monkeypatch.setattr(api, "generate_answer", fake_answer)
    return state


def test_search_returns_hits_with_scores(fake):
    r = client.post("/search", json={"query": "notice period"})
    assert r.status_code == 200
    body = r.json()
    assert body["candidates"] == 40
    hit = body["hits"][0]
    assert hit["number"] == 1
    assert hit["url"].endswith("/comments/p1/_/c1/")
    assert (hit["bm25_rank"], hit["semantic_rank"]) == (1, None)
    assert hit["rrf_score"] == pytest.approx(1 / 61)


def test_ask_returns_answer_citations_and_sources(fake):
    r = client.post("/ask", json={"query": "Can I buy out my notice?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Yes [1]. Also [2]."  # [9] doesn't exist: removed
    assert body["cited"] == [1, 2]
    assert body["invalid_citations"] == [9]
    assert body["refused"] is False
    assert [s["number"] for s in body["sources"]] == [1, 2, 3]  # all shown, cited or not
    assert body["usage"] == {
        "model": "z-ai/glm-5.4", "input_tokens": 1500, "output_tokens": 80, "cost_usd": 0.003,
    }  # fmt: skip
    assert set(body["timings_ms"]) == {"bm25", "llm"}


def test_ask_refusal(fake):
    fake["answer"] = NOT_ENOUGH_INFO
    body = client.post("/ask", json={"query": "best pizza?"}).json()
    assert (body["refused"], body["cited"]) == (True, [])


def test_filters_are_parsed(fake):
    client.post("/search", json={
        "query": "q", "subreddits": ["developersIndia"], "flairs": ["Career"],
        "after": "2026-10-01T00:00:00Z", "before": "2026-11-01T00:00:00Z", "top_k": 5,
    })  # fmt: skip
    request = fake["requests"][0]
    filters = request.filters()
    assert filters.subreddit_keys == ("developersindia",)
    assert filters.flairs == ("Career",)
    assert filters.after == datetime(2026, 10, 1, tzinfo=UTC)
    assert request.top_k == 5


@pytest.mark.parametrize(
    "body",
    [{}, {"query": ""}, {"query": "   "}, {"query": "x" * 1001}, {"query": "q", "top_k": 0},
     {"query": "q", "top_k": 51},
     {"query": "q", "after": "2026-11-01T00:00:00Z", "before": "2026-10-01T00:00:00Z"}],
)  # fmt: skip
def test_bad_requests_are_422(fake, body):
    assert client.post("/search", json=body).status_code == 422
    assert client.post("/ask", json=body).status_code == 422


def test_llm_down_is_502(fake):
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    fake["answer"] = openai.APIConnectionError(request=request)
    r = client.post("/ask", json={"query": "q"})
    assert r.status_code == 502
    assert "LLM call failed" in r.json()["detail"]


def test_no_api_key_is_503(fake):
    fake["answer"] = LLMNotConfigured("OPENROUTER_API_KEY is not set")
    assert client.post("/ask", json={"query": "q"}).status_code == 503


@pytest.mark.parametrize("value, expected", [(True, True), (False, False), (None, None)])
def test_hyde_param_passes_through(fake, value, expected):
    body = {"query": "q"} | ({} if value is None else {"hyde": value})
    assert client.post("/search", json=body).status_code == 200
    assert client.post("/ask", json=body).status_code == 200
    assert [r.hyde for r in fake["requests"]] == [expected, expected]


def test_run_retrieval_hands_hyde_to_the_pipeline(monkeypatch):
    from contextlib import nullcontext

    seen = {}

    def fake_retrieve(conn, query, filters, top_k, *, hyde, rerank):
        seen.update(query=query, top_k=top_k, hyde=hyde, rerank=rerank)
        return retrieval()

    monkeypatch.setattr(api.postgres, "connect", lambda: nullcontext(None))
    monkeypatch.setattr(api.pipeline, "retrieve", fake_retrieve)
    api.run_retrieval(api.SearchRequest(query="q", top_k=4, hyde=True, rerank=False))
    assert seen == {"query": "q", "top_k": 4, "hyde": True, "rerank": False}


def test_ask_cost_includes_hyde(fake, monkeypatch):
    from dataclasses import replace

    monkeypatch.setattr(api, "run_retrieval", lambda r: replace(retrieval(), hyde_cost_usd=0.0001))
    usage = client.post("/ask", json={"query": "q", "hyde": True}).json()["usage"]
    assert usage["cost_usd"] == pytest.approx(0.0031)


def test_search_shows_hyde_text(fake, monkeypatch):
    from dataclasses import replace

    monkeypatch.setattr(
        api, "run_retrieval", lambda r: replace(retrieval(), hyde_text="I bought out 60 days...")
    )
    body = client.post("/search", json={"query": "q", "hyde": True}).json()
    assert body["hyde_text"] == "I bought out 60 days..." and body["hyde_error"] is None


def test_search_without_hyde_has_no_hyde_text(fake):
    body = client.post("/search", json={"query": "q"}).json()
    assert body["hyde_text"] is None and body["hyde_error"] is None


@pytest.mark.parametrize("value", [True, False, None])
def test_rerank_param_passes_through(fake, value):
    body = {"query": "q"} | ({} if value is None else {"rerank": value})
    assert client.post("/search", json=body).status_code == 200
    assert client.post("/ask", json=body).status_code == 200
    assert [r.rerank for r in fake["requests"]] == [value, value]


def test_search_shows_rerank_details(fake, monkeypatch):
    from dataclasses import replace

    def reranked(request):
        r = retrieval(2)
        hits = [replace(h, rerank_score=5.0 - h.rank) for h in r.hits]
        return replace(r, hits=hits, reranked=True)

    monkeypatch.setattr(api, "run_retrieval", reranked)
    body = client.post("/search", json={"query": "q", "rerank": True}).json()
    assert body["reranked"] is True
    assert [(h["rrf_rank"], h["rerank_score"]) for h in body["hits"]] == [(1, 4.0), (2, 3.0)]


def test_search_without_rerank_has_null_scores(fake):
    body = client.post("/search", json={"query": "q"}).json()
    assert body["reranked"] is False and all(h["rerank_score"] is None for h in body["hits"])
