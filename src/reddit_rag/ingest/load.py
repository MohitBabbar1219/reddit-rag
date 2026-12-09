"""Load cleaned threads into Postgres (the `threads` and `comments` tables).

Usage:
    uv run python -m reddit_rag.ingest.load                  # every subreddit in data/raw
    uv run python -m reddit_rag.ingest.load ExperiencedDevs  # just one

For each subreddit: read every downloaded month, clean and rebuild threads
(ingest/threads.py), then write them in ONE transaction. If anything fails
half-way, nothing is written.

Safe to re-run:
- Upsert: rows that already exist are updated (scores change), not duplicated.
- Prune: rows from an earlier run that the current rules no longer keep are
  deleted. So after changing a cleaning rule, re-running leaves exactly what
  the new rules keep. Deleting a thread also deletes its chunks (ON DELETE CASCADE).
"""

import argparse
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import psycopg

from reddit_rag.config import get_settings
from reddit_rag.db.postgres import connect
from reddit_rag.ingest.clean import Rules
from reddit_rag.ingest.threads import Thread, build_threads, read_subreddit, strip_prefix

UPSERT_THREAD = """
INSERT INTO threads (id, subreddit, title, body, flair, score, num_comments, created_utc, permalink)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (id) DO UPDATE SET
    subreddit = EXCLUDED.subreddit, title = EXCLUDED.title, body = EXCLUDED.body,
    flair = EXCLUDED.flair, score = EXCLUDED.score, num_comments = EXCLUDED.num_comments,
    created_utc = EXCLUDED.created_utc, permalink = EXCLUDED.permalink
"""

UPSERT_COMMENT = """
INSERT INTO comments (id, thread_id, parent_comment_id, body, score, created_utc, permalink)
VALUES (%s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (id) DO UPDATE SET
    thread_id = EXCLUDED.thread_id, parent_comment_id = EXCLUDED.parent_comment_id,
    body = EXCLUDED.body, score = EXCLUDED.score,
    created_utc = EXCLUDED.created_utc, permalink = EXCLUDED.permalink
"""

PRUNE_THREADS = "DELETE FROM threads WHERE subreddit = %s AND NOT (id = ANY(%s))"

PRUNE_COMMENTS = """
DELETE FROM comments c USING threads t
WHERE c.thread_id = t.id AND t.subreddit = %s AND NOT (c.id = ANY(%s))
"""


def to_timestamp(created_utc: int | str) -> datetime:
    return datetime.fromtimestamp(int(created_utc), UTC)


def thread_row(post: dict) -> tuple:
    sub = post["subreddit"]
    return (
        post["id"],
        sub.lower(),  # stored lower case so search filters are simple
        post["title"],
        post["selftext"],
        post.get("link_flair_text"),
        post["score"],
        post["num_comments"],
        to_timestamp(post["created_utc"]),
        f"/r/{sub}/comments/{post['id']}/",
    )


def comment_row(comment: dict) -> tuple:
    post_id = strip_prefix(comment["link_id"])
    return (
        comment["id"],
        post_id,
        comment["parent_comment_id"],
        comment["body"],
        comment["score"],
        to_timestamp(comment["created_utc"]),
        # "_" stands in for the URL slug; Reddit accepts any value there
        f"/r/{comment['subreddit']}/comments/{post_id}/_/{comment['id']}/",
    )


def save_threads(conn: psycopg.Connection, subreddit: str, threads: list[Thread]) -> Counter:
    """Upsert these threads and their comments, prune what's no longer kept. One transaction."""
    sub = subreddit.lower()
    thread_rows = [thread_row(t.post) for t in threads]
    comment_rows = [comment_row(c) for t in threads for c in t.comments]

    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(UPSERT_THREAD, thread_rows)
        cur.executemany(UPSERT_COMMENT, comment_rows)
        cur.execute(PRUNE_COMMENTS, (sub, [row[0] for row in comment_rows]))
        pruned_comments = cur.rowcount
        cur.execute(PRUNE_THREADS, (sub, [row[0] for row in thread_rows]))
        pruned_threads = cur.rowcount

    return Counter(
        threads_saved=len(thread_rows),
        comments_saved=len(comment_rows),
        threads_pruned=pruned_threads,
        comments_pruned=pruned_comments,
    )


def load_subreddit(conn: psycopg.Connection, data_dir: Path, subreddit: str, rules: Rules):
    threads, stats = build_threads(
        read_subreddit(data_dir, subreddit, "posts"),
        read_subreddit(data_dir, subreddit, "comments"),
        rules,
    )
    return stats, save_threads(conn, subreddit, threads)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load cleaned threads into Postgres.")
    parser.add_argument("subreddits", nargs="*", help="default: every folder in data/raw")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    subreddits = args.subreddits or sorted(p.name for p in (args.data_dir / "raw").iterdir())
    rules = Rules.from_settings(get_settings())
    with connect() as conn:
        for subreddit in subreddits:
            clean_stats, saved = load_subreddit(conn, args.data_dir, subreddit, rules)
            print(f"\n{subreddit}")
            for key, value in sorted({**clean_stats, **saved}.items()):
                print(f"  {key:34} {value:>9,}")


if __name__ == "__main__":
    main()
