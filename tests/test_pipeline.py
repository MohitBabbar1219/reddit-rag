"""Tests for search/pipeline.py: real Postgres (throwaway DB), fake semantic search."""

from datetime import UTC, datetime

import pytest

from reddit_rag.ingest.chunk import Sizes
from reddit_rag.ingest.index import build_chunks, save_chunks
from reddit_rag.ingest.load import save_threads
from reddit_rag.ingest.threads import Thread
from reddit_rag.search.filters import Filters
from reddit_rag.search.pipeline import retrieve

T0 = int(datetime(2026, 10, 15, tzinfo=UTC).timestamp())


def thread(id, title, comments):
    post = {
        "id": id, "subreddit": "developersIndia", "title": title, "selftext": "",
        "link_flair_text": None, "score": 10, "num_comments": len(comments), "created_utc": T0,
    }  # fmt: skip
    return Thread(
        post=post,
        comments=[
            {
                "id": f"{id}{i}",
                "subreddit": "developersIndia",
                "link_id": f"t3_{id}",
                "parent_comment_id": None,
                "body": body,
                "score": 5,
                "created_utc": T0 + i,
            }
            for i, body in enumerate(comments)
        ],  # fmt: skip
    )


@pytest.fixture
def chunks(migrated_db):
    save_threads(migrated_db, "developersIndia", [
        # One thread whose title matches: all 5 comments match "notice period" via the header
        thread("a", "Notice period buyout", [f"Comment {i} about money" for i in range(5)]),
        thread("b", "Serving my notice period", ["Just serve it"]),
        thread("c", "Laptop advice", ["Get a ThinkPad"]),
    ])  # fmt: skip
    built, _ = build_chunks(migrated_db, Sizes(context_chars=200, max_chars=2000))
    save_chunks(migrated_db, built)
    return {(c.thread_id, c.comment_id): c for c in built}


def fake_semantic(results):
    return lambda query, filters, k: results[:k]


def test_hits_carry_ranks_and_scores_from_both_searches(migrated_db, chunks):
    laptop = chunks[("c", "c0")].id
    serve = chunks[("b", "b0")].id
    result = retrieve(
        migrated_db, "notice period", top_k=8, semantic=fake_semantic([(serve, 0.9), (laptop, 0.5)])
    )
    by_id = {h.source.chunk_id: h for h in result.hits}

    assert by_id[serve].bm25_rank is not None and by_id[serve].semantic_rank == 1
    assert by_id[serve].semantic_score == 0.9
    assert by_id[laptop].bm25_rank is None  # semantic only
    assert by_id[laptop].semantic_rank == 2
    assert result.hits[0].source.chunk_id == serve  # the only chunk found by both
    assert [h.rank for h in result.hits] == list(range(1, len(result.hits) + 1))
    assert set(result.timings_ms) == {"bm25", "semantic", "thread_ids", "fetch"}


def test_caps_chunks_per_thread(migrated_db, chunks):
    result = retrieve(migrated_db, "notice period", top_k=8, semantic=fake_semantic([]))
    per_thread = [h.source.thread_id for h in result.hits]
    assert per_thread.count("a") == 3  # MAX_CHUNKS_PER_THREAD, though 6 chunks matched
    assert "b" in per_thread
    assert result.candidates > len(result.hits)
    assert result.thread_ranking[:2] == ["a", "b"]  # every thread found, once, best first


def test_top_k_and_filters_pass_through(migrated_db, chunks):
    seen = {}

    def semantic(query, filters, k):
        seen.update(filters=filters, k=k)
        return []

    filters = Filters(subreddits=("developersIndia",))
    result = retrieve(migrated_db, "notice period", filters, top_k=2, semantic=semantic)
    assert len(result.hits) == 2
    assert seen == {"filters": filters, "k": 50}


def test_nothing_found(migrated_db, chunks):
    result = retrieve(migrated_db, "kubernetes", semantic=fake_semantic([]))
    assert (result.hits, result.sources, result.candidates) == ([], [], 0)
    assert result.thread_ranking == []


def test_zero_weight_skips_that_search(migrated_db, chunks, monkeypatch):
    from reddit_rag.config import get_settings

    laptop = chunks[("c", "c0")].id
    monkeypatch.setenv("BM25_WEIGHT", "0")
    get_settings.cache_clear()
    try:
        result = retrieve(migrated_db, "notice period", semantic=fake_semantic([(laptop, 0.5)]))
    finally:
        monkeypatch.delenv("BM25_WEIGHT")
        get_settings.cache_clear()
    assert [h.source.chunk_id for h in result.hits] == [laptop]  # BM25 never ran
    assert "bm25" not in result.timings_ms


def test_both_weights_zero_is_an_error(migrated_db, chunks, monkeypatch):
    from reddit_rag.config import get_settings

    monkeypatch.setenv("BM25_WEIGHT", "0")
    monkeypatch.setenv("SEMANTIC_WEIGHT", "0")
    get_settings.cache_clear()
    try:
        with pytest.raises(ValueError):
            retrieve(migrated_db, "x", semantic=fake_semantic([]))
    finally:
        monkeypatch.delenv("BM25_WEIGHT")
        monkeypatch.delenv("SEMANTIC_WEIGHT")
        get_settings.cache_clear()


def recording_semantic(results, calls):
    def search(text, filters, k, as_document=False):
        calls.append((text, as_document))
        return results[:k]

    return search


def test_hyde_searches_semantic_with_the_fake_answer(migrated_db, chunks):
    from reddit_rag.llm import Reply

    laptop = chunks[("c", "c0")].id
    calls = []
    result = retrieve(
        migrated_db, "notice period", hyde=True,
        semantic=recording_semantic([(laptop, 0.5)], calls),
        write_hyde=lambda q: Reply(f"fake answer to {q}", "m", 1, 1, 0.0002, 0.1),
    )  # fmt: skip
    assert calls == [("fake answer to notice period", True)]  # embedded as a document
    assert result.hyde_text == "fake answer to notice period" and result.hyde_error is None
    assert result.hyde_cost_usd == 0.0002 and "hyde" in result.timings_ms
    assert any(h.bm25_rank for h in result.hits)  # BM25 still ran, on the question


def test_hyde_failure_falls_back_to_the_question(migrated_db, chunks):
    from reddit_rag.llm import LLMError

    def broken(q):
        raise LLMError("model down")

    calls = []
    result = retrieve(
        migrated_db, "notice period", hyde=True,
        semantic=recording_semantic([], calls), write_hyde=broken,
    )  # fmt: skip
    assert calls == [("notice period", False)]
    assert result.hyde_text is None and "model down" in result.hyde_error


def test_hyde_off_by_default(migrated_db, chunks):
    def must_not_run(q):
        raise AssertionError("HyDE ran")

    calls = []
    result = retrieve(
        migrated_db, "notice period", semantic=recording_semantic([], calls),
        write_hyde=must_not_run,
    )  # fmt: skip
    assert calls == [("notice period", False)] and result.hyde_text is None


class FakeReranker:
    """Scores each text by a word it contains; records what it was asked to score."""

    def __init__(self, best_word):
        self.best_word, self.seen = best_word, []

    def scores(self, query, texts):
        self.seen.append(list(texts))
        return [10.0 if self.best_word in t else 0.0 for t in texts]


def test_rerank_reorders_the_pool(migrated_db, chunks):
    laptop, serve = chunks[("c", "c0")].id, chunks[("b", "b0")].id
    reranker = FakeReranker("ThinkPad")
    result = retrieve(  # without reranking, "serve" (found by both searches) would lead
        migrated_db, "notice period", top_k=3, rerank=True, reranker=reranker,
        semantic=fake_semantic([(serve, 0.9), (laptop, 0.1)]),
    )  # fmt: skip
    first = result.hits[0]
    assert first.source.chunk_id == laptop and first.rerank_score == 10.0
    assert first.rrf_rank > 1  # it moved up
    assert result.reranked and "rerank" in result.timings_ms
    assert result.thread_ranking[0] == "c"
    assert len(result.hits) == 3


def test_rerank_pool_is_capped_per_thread_and_limited(migrated_db, chunks, monkeypatch):
    from reddit_rag.config import get_settings

    monkeypatch.setenv("RERANK_TOP_N", "4")
    get_settings.cache_clear()
    reranker = FakeReranker("nothing")
    try:
        retrieve(migrated_db, "notice period", rerank=True, reranker=reranker,
                 semantic=fake_semantic([]))  # fmt: skip
    finally:
        monkeypatch.delenv("RERANK_TOP_N")
        get_settings.cache_clear()
    (pool,) = reranker.seen
    assert len(pool) == 4  # RERANK_TOP_N
    assert sum("Notice period buyout" in t for t in pool) <= 3  # thread "a" capped at 3


def test_equal_rerank_scores_keep_rrf_order(migrated_db, chunks):
    off = retrieve(migrated_db, "notice period", semantic=fake_semantic([]))
    on = retrieve(migrated_db, "notice period", rerank=True, reranker=FakeReranker("zzz"),
                  semantic=fake_semantic([]))  # fmt: skip
    assert [h.source.chunk_id for h in on.hits] == [h.source.chunk_id for h in off.hits]
    assert all(h.rerank_score is None for h in off.hits) and not off.reranked
