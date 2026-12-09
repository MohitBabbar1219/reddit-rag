"""Turn chunk IDs from search into what the answer step needs: text, links, context.

Search (BM25, Qdrant, RRF) only deals in chunk IDs. Postgres is the source of
truth, so the text and Reddit links always come from here (design doc §7).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from reddit_rag.ingest.chunk import snippet

REDDIT = "https://www.reddit.com"
TITLE_CHARS = 120  # a fallback title (post opening) is cut to this, at a word boundary

FETCH_SQL = """
SELECT c.id, c.thread_id, c.comment_id, c.chunk_type, c.part, c.text, c.subreddit,
       -- Mods sometimes remove a title (blank after cleaning): use the post's opening instead
       CASE WHEN t.title <> '' THEN t.title ELSE left(t.body, 400) END AS title,
       t.flair,
       COALESCE(cm.score, t.score)             AS score,
       COALESCE(cm.created_utc, t.created_utc) AS created_utc,
       COALESCE(cm.permalink, t.permalink)     AS permalink
FROM chunks c
JOIN threads t ON t.id = c.thread_id
LEFT JOIN comments cm ON cm.id = c.comment_id
WHERE c.id = ANY(%s)
"""


@dataclass(frozen=True)
class Source:
    """One chunk, ready to show to the LLM and to cite."""

    chunk_id: UUID
    thread_id: str
    comment_id: str | None  # None for a post chunk
    chunk_type: str  # "post" or "comment"
    part: int  # >0 when a long post/comment was split
    text: str  # the chunk as indexed, incl. its "Thread:/Replying to:" context lines
    subreddit: str
    thread_title: str
    flair: str | None
    score: int  # Reddit score of the comment (or of the post, for post chunks)
    created_utc: datetime
    url: str  # link to the exact comment, or to the post


def fetch_sources(conn: psycopg.Connection, chunk_ids: Sequence[UUID]) -> list[Source]:
    """Sources for these chunks, in the SAME order as given (the ranking).

    IDs not in Postgres (e.g. deleted since Qdrant was last synced) are skipped,
    so the caller may get fewer sources than IDs.
    """
    if not chunk_ids:
        return []
    with conn.cursor(row_factory=dict_row) as cur:
        rows = {row["id"]: row for row in cur.execute(FETCH_SQL, (list(chunk_ids),))}
    return [
        Source(
            chunk_id=row["id"],
            thread_id=row["thread_id"],
            comment_id=row["comment_id"],
            chunk_type=row["chunk_type"],
            part=row["part"],
            text=row["text"],
            subreddit=row["subreddit"],
            thread_title=snippet(row["title"], TITLE_CHARS),
            flair=row["flair"],
            score=row["score"],
            created_utc=row["created_utc"],
            url=REDDIT + row["permalink"],
        )
        for chunk_id in chunk_ids
        if (row := rows.get(chunk_id))
    ]


def thread_ids(conn: psycopg.Connection, chunk_ids: Sequence[UUID]) -> dict[UUID, str]:
    """Chunk ID -> thread ID, for the per-thread cap (search/rrf.py: cap_per_thread)."""
    if not chunk_ids:
        return {}
    return dict(
        conn.execute("SELECT id, thread_id FROM chunks WHERE id = ANY(%s)", (list(chunk_ids),))
    )
