"""Tests for search/bm25.py, on a throwaway database with a few real-looking threads."""

from datetime import UTC, datetime
from uuid import UUID

import pytest

from reddit_rag.ingest.chunk import Sizes
from reddit_rag.ingest.index import build_chunks, save_chunks
from reddit_rag.ingest.load import save_threads
from reddit_rag.ingest.threads import Thread
from reddit_rag.search.bm25 import bm25_search
from reddit_rag.search.filters import Filters

SEPT = int(datetime(2026, 9, 15, tzinfo=UTC).timestamp())
OCT = int(datetime(2026, 10, 15, tzinfo=UTC).timestamp())


def thread(id, sub, title, when, flair=None, comments=()):
    post = {
        "id": id, "subreddit": sub, "title": title, "selftext": "", "link_flair_text": flair,
        "score": 10, "num_comments": len(comments), "created_utc": when,
    }  # fmt: skip
    return Thread(
        post=post,
        comments=[
            {
                "id": f"{id}_{i}",
                "subreddit": sub,
                "link_id": f"t3_{id}",
                "parent_comment_id": None,
                "body": body,
                "score": 5,
                "created_utc": when + 60,
            }
            for i, body in enumerate(comments)
        ],  # fmt: skip
    )


@pytest.fixture
def db(migrated_db):
    save_threads(migrated_db, "developersIndia", [
        thread("d1", "developersIndia", "Notice period buyout at TCS", SEPT, "Career",
               ["Negotiate the buyout with your new employer"]),
        thread("d2", "developersIndia", "Best laptop for Java development", OCT, "Help"),
    ])  # fmt: skip
    save_threads(migrated_db, "cscareerquestions", [
        thread("c1", "cscareerquestions", "Is a 90 day notice period normal?", OCT, None),
    ])  # fmt: skip
    chunks, _ = build_chunks(migrated_db, Sizes(context_chars=200, max_chars=2000))
    save_chunks(migrated_db, chunks)
    return migrated_db


def thread_ids(conn, results):
    ids = [chunk_id for chunk_id, _ in results]
    rows = dict(conn.execute("SELECT id, thread_id FROM chunks WHERE id = ANY(%s)", (ids,)))
    return [rows[i] for i in ids]


def test_returns_ids_and_scores_best_first(db):
    results = bm25_search(db, "notice period buyout")
    assert all(isinstance(i, UUID) and isinstance(s, float) for i, s in results)
    assert [s for _, s in results] == sorted((s for _, s in results), reverse=True)
    assert thread_ids(db, results)[0] == "d1"  # the only chunk with all three words
    assert "d2" not in thread_ids(db, results)  # the laptop thread shares no words


def test_stemming(db):
    assert "d1" in thread_ids(db, bm25_search(db, "negotiating"))


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_returns_nothing(db, query):
    assert bm25_search(db, query) == []


def test_punctuation_and_operators_are_just_text(db):
    results = bm25_search(db, 'TCS "buyout" AND (notice)?! * C++ 50%')
    assert thread_ids(db, results)[0] == "d1"


def test_subreddit_filter_ignores_case(db):
    results = bm25_search(db, "notice period", Filters(subreddits=("CSCareerQuestions",)))
    assert set(thread_ids(db, results)) == {"c1"}


def test_several_subreddits(db):
    filters = Filters(subreddits=("developersindia", "cscareerquestions"))
    assert set(thread_ids(db, bm25_search(db, "notice period", filters))) == {"d1", "c1"}


def test_date_filter(db):
    october = Filters(
        after=datetime(2026, 10, 1, tzinfo=UTC), before=datetime(2026, 11, 1, tzinfo=UTC)
    )
    assert set(thread_ids(db, bm25_search(db, "notice period", october))) == {"c1"}


def test_flair_filter(db):
    results = bm25_search(db, "notice period", Filters(flairs=("Career",)))
    assert set(thread_ids(db, results)) == {"d1"}


def test_k_limits_results(db):
    assert len(bm25_search(db, "notice period buyout negotiate", k=1)) == 1


def test_filters_reject_backwards_dates():
    with pytest.raises(ValueError):
        Filters(after=datetime(2026, 11, 1, tzinfo=UTC), before=datetime(2026, 10, 1, tzinfo=UTC))


def chunk_types(conn, results):
    ids = [chunk_id for chunk_id, _ in results]
    rows = dict(conn.execute("SELECT id, chunk_type FROM chunks WHERE id = ANY(%s)", (ids,)))
    return sorted(rows[i] for i in ids)


def test_body_field_skips_the_comment_header(db):
    # "TCS" is only in d1's title: the post chunk, and the comment's "Thread:" header
    assert chunk_types(db, bm25_search(db, "TCS", field="text")) == ["comment", "post"]
    assert chunk_types(db, bm25_search(db, "TCS", field="body")) == ["post"]
    # The comment's own words still match in both
    assert "comment" in chunk_types(db, bm25_search(db, "negotiate", field="body"))


def test_body_column_strips_only_the_header(db):
    text, body = db.execute("SELECT text, body FROM chunks WHERE comment_id = 'd1_0'").fetchone()
    assert text.startswith("Thread: Notice period buyout at TCS\n\n")
    assert body == "Negotiate the buyout with your new employer"


def test_unknown_field_is_rejected(db):
    with pytest.raises(ValueError):
        bm25_search(db, "TCS", field="title")  # type: ignore[arg-type]
