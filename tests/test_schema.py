"""Tests for the tables in migrations/001_create_tables.sql.

Each test checks one rule the schema is supposed to enforce.
"""

import uuid

import psycopg
import pytest

NOW = "2026-01-15 10:00:00+00"


def add_thread(conn, thread_id="t1"):
    conn.execute(
        """INSERT INTO threads (id, subreddit, title, score, num_comments, created_utc, permalink)
           VALUES (%s, 'cscareerquestionsin', 'Notice period buyout?', 10, 5, %s, '/r/x/1')""",
        (thread_id, NOW),
    )


def add_comment(conn, comment_id="c1", thread_id="t1", parent=None):
    conn.execute(
        """INSERT INTO comments (id, thread_id, parent_comment_id, body, score, created_utc,
                                 permalink)
           VALUES (%s, %s, %s, 'They can refuse it.', 3, %s, '/r/x/1/c1')""",
        (comment_id, thread_id, parent, NOW),
    )


def add_chunk(conn, chunk_type, comment_id=None, thread_id="t1"):
    conn.execute(
        """INSERT INTO chunks (id, thread_id, comment_id, chunk_type, text, subreddit, created_utc)
           VALUES (%s, %s, %s, %s, 'some text', 'cscareerquestionsin', %s)""",
        (uuid.uuid4(), thread_id, comment_id, chunk_type, NOW),
    )


def count(conn, table):
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_full_thread_can_be_stored(migrated_db):
    add_thread(migrated_db)
    add_comment(migrated_db, "c1")
    add_comment(migrated_db, "c2", parent="c1")  # reply to a comment
    add_chunk(migrated_db, "post")
    add_chunk(migrated_db, "comment", comment_id="c1")

    assert count(migrated_db, "threads") == 1
    assert count(migrated_db, "comments") == 2
    assert count(migrated_db, "chunks") == 2


def test_body_defaults_to_empty_and_flair_can_be_null(migrated_db):
    add_thread(migrated_db)
    body, flair = migrated_db.execute("SELECT body, flair FROM threads").fetchone()
    assert body == ""
    assert flair is None


def test_comment_needs_an_existing_thread(migrated_db):
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        add_comment(migrated_db, thread_id="does-not-exist")


def test_parent_comment_may_be_missing(migrated_db):
    # The parent was filtered out during cleaning: this must still be allowed
    add_thread(migrated_db)
    add_comment(migrated_db, "c2", parent="filtered-out-comment")
    assert count(migrated_db, "comments") == 1


def test_chunk_type_must_be_post_or_comment(migrated_db):
    add_thread(migrated_db)
    with pytest.raises(psycopg.errors.CheckViolation):
        add_chunk(migrated_db, "video")


def test_post_chunk_cannot_have_a_comment(migrated_db):
    add_thread(migrated_db)
    add_comment(migrated_db, "c1")
    with pytest.raises(psycopg.errors.CheckViolation):
        add_chunk(migrated_db, "post", comment_id="c1")


def test_comment_chunk_must_have_a_comment(migrated_db):
    add_thread(migrated_db)
    with pytest.raises(psycopg.errors.CheckViolation):
        add_chunk(migrated_db, "comment", comment_id=None)


def test_deleting_a_thread_deletes_its_comments_and_chunks(migrated_db):
    add_thread(migrated_db)
    add_comment(migrated_db, "c1")
    add_chunk(migrated_db, "post")
    add_chunk(migrated_db, "comment", comment_id="c1")

    migrated_db.execute("DELETE FROM threads WHERE id = 't1'")

    assert count(migrated_db, "comments") == 0
    assert count(migrated_db, "chunks") == 0
