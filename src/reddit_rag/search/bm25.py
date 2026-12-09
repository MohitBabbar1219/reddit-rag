"""Keyword search: BM25 over chunk text, using ParadeDB's index (migration 002).

Good at exact words: company names, "notice period", "L5", "TCS".
Returns chunk IDs and BM25 scores, best first. The text is fetched later (task 7.4).
"""

from uuid import UUID

import psycopg
from psycopg import sql

from reddit_rag.search.filters import NO_FILTERS, Filters


def bm25_search(
    conn: psycopg.Connection, query: str, filters: Filters = NO_FILTERS, k: int = 50
) -> list[tuple[UUID, float]]:
    """Top-k chunks matching ANY of the query's words, ranked by BM25.

    `|||` treats the query as plain words (no query syntax), so user input with
    quotes, "AND", "C++" or "?" is safe. Words are stemmed and lower-cased the
    same way the index was built ("negotiating" matches "negotiate").

    Note: filters on subreddit add a constant to every score. Order is unaffected,
    and RRF only uses order, so we don't correct for it.
    """
    if not query.strip():
        return []

    conditions = [sql.SQL("text ||| %s")]
    params: list = [query]
    if filters.subreddit_keys:
        conditions.append(sql.SQL("subreddit = ANY(%s)"))
        params.append(list(filters.subreddit_keys))
    if filters.after:
        conditions.append(sql.SQL("created_utc >= %s"))
        params.append(filters.after)
    if filters.before:
        conditions.append(sql.SQL("created_utc < %s"))
        params.append(filters.before)
    if filters.flairs:
        # Flair lives on the thread, not the chunk
        conditions.append(sql.SQL("thread_id IN (SELECT id FROM threads WHERE flair = ANY(%s))"))
        params.append(list(filters.flairs))

    query_sql = sql.SQL(
        "SELECT id, pdb.score(id) AS score FROM chunks WHERE {} ORDER BY score DESC LIMIT %s"
    ).format(sql.SQL(" AND ").join(conditions))
    params.append(k)
    return [(row[0], float(row[1])) for row in conn.execute(query_sql, params)]
