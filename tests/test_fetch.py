"""Tests for search/fetch.py on a throwaway database."""

import uuid
from datetime import UTC, datetime

import pytest

from reddit_rag.ingest.chunk import Sizes
from reddit_rag.ingest.index import build_chunks, save_chunks
from reddit_rag.ingest.load import save_threads
from reddit_rag.ingest.threads import Thread
from reddit_rag.search.fetch import fetch_sources, thread_ids

T0 = int(datetime(2026, 10, 15, tzinfo=UTC).timestamp())


@pytest.fixture
def chunks(migrated_db):
    post = {
        "id": "p1", "subreddit": "developersIndia", "title": "Notice period buyout",
        "selftext": "Can I buy out 60 days?", "link_flair_text": "Career",
        "score": 40, "num_comments": 1, "created_utc": T0,
    }  # fmt: skip
    comment = {
        "id": "c1", "subreddit": "developersIndia", "link_id": "t3_p1", "parent_comment_id": None,
        "body": "Yes, ask HR for the buyout amount.", "score": 7, "created_utc": T0 + 60,
    }  # fmt: skip
    save_threads(migrated_db, "developersIndia", [Thread(post=post, comments=[comment])])
    built, _ = build_chunks(migrated_db, Sizes(context_chars=200, max_chars=2000))
    save_chunks(migrated_db, built)
    return {c.chunk_type: c for c in built}


def test_comment_source_has_comment_link_score_and_thread_context(migrated_db, chunks):
    [src] = fetch_sources(migrated_db, [chunks["comment"].id])
    assert src.comment_id == "c1"
    assert src.text == chunks["comment"].text  # includes "Thread: ..." line
    assert src.thread_title == "Notice period buyout"
    assert src.flair == "Career"
    assert src.score == 7  # the comment's, not the post's
    assert src.created_utc == datetime.fromtimestamp(T0 + 60, UTC)
    assert src.url.startswith("https://www.reddit.com/r/")
    assert src.url.endswith("/comments/p1/_/c1/")


def test_post_source_links_to_the_post(migrated_db, chunks):
    [src] = fetch_sources(migrated_db, [chunks["post"].id])
    assert (src.comment_id, src.score) == (None, 40)
    assert src.url.endswith("/comments/p1/")


def test_keeps_the_given_order(migrated_db, chunks):
    ids = [chunks["comment"].id, chunks["post"].id]
    assert [s.chunk_id for s in fetch_sources(migrated_db, ids)] == ids
    assert [s.chunk_id for s in fetch_sources(migrated_db, ids[::-1])] == ids[::-1]


def test_unknown_ids_are_skipped(migrated_db, chunks):
    ids = [uuid.uuid4(), chunks["post"].id]
    assert [s.chunk_id for s in fetch_sources(migrated_db, ids)] == [chunks["post"].id]


def test_empty(migrated_db):
    assert fetch_sources(migrated_db, []) == []
    assert thread_ids(migrated_db, []) == {}


def test_thread_ids(migrated_db, chunks):
    ids = [c.id for c in chunks.values()]
    assert thread_ids(migrated_db, ids) == {i: "p1" for i in ids}


def test_removed_title_falls_back_to_the_post_opening(migrated_db):
    post = {
        "id": "p2", "subreddit": "developersIndia", "title": "",
        "selftext": "My manager says the buyout needs approval.\n\nIs that legal? " + "x " * 100,
        "link_flair_text": None, "score": 5, "num_comments": 0, "created_utc": T0,
    }  # fmt: skip
    save_threads(migrated_db, "developersIndia", [Thread(post=post, comments=[])])
    built, _ = build_chunks(migrated_db, Sizes(context_chars=200, max_chars=2000))
    save_chunks(migrated_db, built)
    (src,) = fetch_sources(migrated_db, [built[0].id])
    assert src.thread_title.startswith("My manager says the buyout needs approval. Is that legal?")
    assert len(src.thread_title) <= 121 and src.thread_title.endswith("…")
