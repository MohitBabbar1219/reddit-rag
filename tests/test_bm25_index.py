"""Tests for the BM25 index in migrations/002_chunks_bm25_index.sql.

These check the behaviour we rely on: stemming, ranking, filters,
and that Postgres actually uses the BM25 index.
"""

import uuid

NOW = "2026-01-15 10:00:00+00"


def add_chunks(conn, rows):
    """rows: list of (text, subreddit, created_utc). Returns their ids in the same order."""
    conn.execute(
        """INSERT INTO threads (id, subreddit, title, score, num_comments, created_utc, permalink)
           VALUES ('t1', 'x', 'title', 1, 1, %s, '/r/x/1')""",
        (NOW,),
    )
    ids = []
    for text, subreddit, created in rows:
        chunk_id = uuid.uuid4()
        conn.execute(
            """INSERT INTO chunks (id, thread_id, chunk_type, text, subreddit, created_utc)
               VALUES (%s, 't1', 'post', %s, %s, %s)""",
            (chunk_id, text, subreddit, created),
        )
        ids.append(chunk_id)
    return ids


def search(conn, query, subreddit=None):
    """Returns matching chunk ids, best first."""
    sql = "SELECT id FROM chunks WHERE text ||| %s"
    params = [query]
    if subreddit:
        sql += " AND subreddit === %s"
        params.append(subreddit)
    sql += " ORDER BY pdb.score(id) DESC LIMIT 50"
    return [row[0] for row in conn.execute(sql, params)]


def test_finds_chunks_containing_the_words(migrated_db):
    match, no_match = add_chunks(
        migrated_db,
        [
            ("My company refused my notice period buyout", "a", NOW),
            ("Best laptop for coding", "a", NOW),
        ],
    )
    results = search(migrated_db, "notice period")
    assert match in results
    assert no_match not in results


def test_stemming_matches_other_word_forms(migrated_db):
    (chunk,) = add_chunks(migrated_db, [("They refused all buyouts last year", "a", NOW)])
    # "buyout" finds "buyouts", "refusing" finds "refused"
    assert search(migrated_db, "buyout") == [chunk]
    assert search(migrated_db, "refusing") == [chunk]


def test_search_is_case_insensitive(migrated_db):
    (chunk,) = add_chunks(migrated_db, [("Joined TCS as a fresher", "a", NOW)])
    assert search(migrated_db, "tcs") == [chunk]


def test_rare_words_count_more_than_common_ones(migrated_db):
    # "job" is in every chunk, so it says little. "buyout" is in one, so it says a lot.
    has_rare, has_common = add_chunks(
        migrated_db,
        [
            ("job buyout", "a", NOW),
            ("job job", "a", NOW),
            ("job offer", "a", NOW),
            ("job hunt", "a", NOW),
        ],
    )[:2]
    results = search(migrated_db, "job buyout")
    assert results[0] == has_rare


def test_short_focused_chunk_beats_long_rambling_one(migrated_db):
    filler = " ".join(["something unrelated"] * 40)
    short, long = add_chunks(
        migrated_db,
        [
            ("Notice period question", "a", NOW),
            (f"Notice {filler}", "a", NOW),
        ],
    )
    assert search(migrated_db, "notice") == [short, long]


def test_subreddit_filter_is_exact(migrated_db):
    india, us = add_chunks(
        migrated_db,
        [
            ("notice period", "cscareerquestionsin", NOW),
            ("notice period", "cscareerquestions", NOW),
        ],
    )
    # 'cscareerquestions' must not also match 'cscareerquestionsin'
    assert search(migrated_db, "notice", subreddit="cscareerquestions") == [us]
    assert search(migrated_db, "notice", subreddit="cscareerquestionsin") == [india]


def test_query_uses_the_bm25_index(migrated_db):
    plan = migrated_db.execute(
        """EXPLAIN SELECT id FROM chunks WHERE text ||| 'notice'
           ORDER BY pdb.score(id) DESC LIMIT 50"""
    ).fetchall()
    plan_text = "\n".join(row[0] for row in plan)
    assert "ParadeDB" in plan_text
    assert "chunks_bm25_idx" in plan_text
