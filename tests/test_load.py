"""Tests for ingest/load.py. Uses a throwaway database (needs Postgres running)."""

from datetime import UTC, datetime

import psycopg
import pytest

from reddit_rag.ingest.load import comment_row, save_threads, thread_row
from reddit_rag.ingest.threads import Thread

T0 = 1790000000  # 2026-09-21 UTC


def post(id, sub="ExperiencedDevs", score=10, title="How do you handle on-call?"):
    return {
        "id": id, "subreddit": sub, "title": title, "selftext": "Body",
        "link_flair_text": "Career/Workplace", "score": score, "num_comments": 3,
        "created_utc": T0,
    }  # fmt: skip


def comment(id, post_id, parent=None, sub="ExperiencedDevs", score=5):
    return {
        "id": id, "subreddit": sub, "link_id": f"t3_{post_id}", "parent_comment_id": parent,
        "body": "Rotate weekly.", "score": score, "created_utc": T0 + 60,
    }  # fmt: skip


def thread(post_id, *comment_ids, sub="ExperiencedDevs"):
    return Thread(
        post=post(post_id, sub=sub), comments=[comment(c, post_id, sub=sub) for c in comment_ids]
    )


def ids(conn, table):
    return sorted(r[0] for r in conn.execute(f"SELECT id FROM {table}"))


# ---------- Row building (no database) ----------


def test_thread_row():
    row = thread_row(post("abc"))
    assert row[1] == "experienceddevs"  # lower case
    assert row[7] == datetime.fromtimestamp(T0, UTC)
    assert row[8] == "/r/ExperiencedDevs/comments/abc/"


def test_comment_row():
    row = comment_row(comment("c1", "abc", parent="c0"))
    assert row[1] == "abc"  # thread id without the t3_ prefix
    assert row[2] == "c0"
    assert row[6] == "/r/ExperiencedDevs/comments/abc/_/c1/"


# ---------- Saving ----------


def test_saves_threads_and_comments(migrated_db):
    saved = save_threads(migrated_db, "ExperiencedDevs", [thread("p1", "a", "b")])
    assert saved["threads_saved"] == 1
    assert saved["comments_saved"] == 2
    assert ids(migrated_db, "threads") == ["p1"]
    assert ids(migrated_db, "comments") == ["a", "b"]


def test_reply_link_is_stored(migrated_db):
    t = Thread(post=post("p1"), comments=[comment("a", "p1"), comment("b", "p1", parent="a")])
    save_threads(migrated_db, "ExperiencedDevs", [t])
    parent = migrated_db.execute("SELECT parent_comment_id FROM comments WHERE id = 'b'")
    assert parent.fetchone()[0] == "a"


def test_rerun_updates_instead_of_duplicating(migrated_db):
    save_threads(migrated_db, "ExperiencedDevs", [thread("p1", "a")])
    newer = Thread(post=post("p1", score=99), comments=[comment("a", "p1", score=42)])
    save_threads(migrated_db, "ExperiencedDevs", [newer])

    assert ids(migrated_db, "threads") == ["p1"]
    assert migrated_db.execute("SELECT score FROM threads").fetchone()[0] == 99
    assert migrated_db.execute("SELECT score FROM comments").fetchone()[0] == 42


def test_rerun_prunes_what_is_no_longer_kept(migrated_db):
    save_threads(migrated_db, "ExperiencedDevs", [thread("p1", "a", "b"), thread("p2", "c")])
    # New rules: p2 is gone entirely, and comment b no longer passes
    saved = save_threads(migrated_db, "ExperiencedDevs", [thread("p1", "a")])

    assert ids(migrated_db, "threads") == ["p1"]
    assert ids(migrated_db, "comments") == ["a"]
    assert saved["threads_pruned"] == 1  # p2
    assert saved["comments_pruned"] == 2  # b, and c (it was under p2)


def test_prune_leaves_other_subreddits_alone(migrated_db):
    save_threads(migrated_db, "developersIndia", [thread("d1", "x", sub="developersIndia")])
    save_threads(migrated_db, "ExperiencedDevs", [thread("p1", "a")])
    save_threads(migrated_db, "ExperiencedDevs", [])  # all ExperiencedDevs threads gone

    assert ids(migrated_db, "threads") == ["d1"]
    assert ids(migrated_db, "comments") == ["x"]


def test_failure_writes_nothing(migrated_db):
    broken = Thread(post=post("p1"), comments=[comment("a", "not_saved_post")])  # bad FK
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        save_threads(migrated_db, "ExperiencedDevs", [broken])
    assert ids(migrated_db, "threads") == []
