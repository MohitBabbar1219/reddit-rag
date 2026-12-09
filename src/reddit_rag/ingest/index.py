"""Index job: make every chunk searchable by keyword (Postgres) and meaning (Qdrant).

Usage (after `ingest.load`):
    uv run python -m reddit_rag.ingest.index

Steps:
1. Build all chunks from the `threads` and `comments` tables (ingest/chunk.py).
2. Postgres: upsert them into `chunks` (the BM25 index updates itself),
   and delete chunks that are no longer produced. One transaction.
3. Qdrant: embed only chunks that are new or whose text changed, upsert the
   vectors, and delete points for chunks that no longer exist.

Safe to stop and re-run (resumable): vectors are saved in groups as we go, and
each point stores a hash of the text it was made from. On the next run, chunks
whose hash already matches are skipped. A changed cleaning or chunking rule
re-embeds only the chunks it actually changed.

Postgres and Qdrant use the same chunk ID (ingest/chunk.py: chunk_id), so a
Qdrant hit maps straight to its row in Postgres. Qdrant stores no text, only
what search filters need; the text lives in Postgres.
"""

import hashlib
import time
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence

import psycopg
from psycopg.rows import dict_row
from qdrant_client import QdrantClient
from qdrant_client.models import PointIdsList, PointStruct
from tqdm import tqdm

from reddit_rag.config import get_settings
from reddit_rag.db.postgres import connect
from reddit_rag.db.qdrant import ensure_collection
from reddit_rag.embedding import Embedder, get_embedder
from reddit_rag.ingest.chunk import Chunk, Sizes, thread_chunks

EMBED_GROUP = 2048  # chunks embedded and saved to Qdrant at a time (one progress step)
# Points per Qdrant request. Qdrant rejects requests over 32 MB, and 2048 vectors of
# 1024 dims as JSON are ~45 MB (hit in 8.6 with Qwen3). 256 x 4096 dims is still ~23 MB.
UPSERT_BATCH = 256

UPSERT_CHUNK = """
INSERT INTO chunks (id, thread_id, comment_id, chunk_type, part, text, subreddit, created_utc)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (id) DO UPDATE SET
    thread_id = EXCLUDED.thread_id, comment_id = EXCLUDED.comment_id,
    chunk_type = EXCLUDED.chunk_type, part = EXCLUDED.part, text = EXCLUDED.text,
    subreddit = EXCLUDED.subreddit, created_utc = EXCLUDED.created_utc
"""

# Only rows whose text actually changed get rewritten (and re-indexed for BM25).
UPSERT_CHUNK_IF_CHANGED = UPSERT_CHUNK + " WHERE chunks.text IS DISTINCT FROM EXCLUDED.text"

PRUNE_CHUNKS = "DELETE FROM chunks WHERE NOT (id = ANY(%s))"


# ---------- 1. Build ----------


def build_chunks(conn: psycopg.Connection, sizes: Sizes) -> tuple[list[Chunk], dict[str, str]]:
    """Every chunk for every thread in Postgres, plus each thread's flair (for Qdrant filters)."""
    with conn.cursor(row_factory=dict_row) as cur:
        threads = cur.execute(
            "SELECT id, subreddit, title, body, flair, created_utc FROM threads ORDER BY id"
        ).fetchall()
        comments_by_thread: dict[str, list[dict]] = defaultdict(list)
        for row in cur.execute(
            "SELECT id, thread_id, parent_comment_id, body, created_utc FROM comments"
            " ORDER BY created_utc, id"
        ):
            comments_by_thread[row["thread_id"]].append(row)

    chunks = [
        chunk
        for thread in threads
        for chunk in thread_chunks(thread, comments_by_thread[thread["id"]], sizes)
    ]
    flair_by_thread = {t["id"]: t["flair"] for t in threads if t["flair"]}
    return chunks, flair_by_thread


# ---------- 2. Postgres ----------


def chunk_row(chunk: Chunk) -> tuple:
    return (
        chunk.id, chunk.thread_id, chunk.comment_id, chunk.chunk_type, chunk.part,
        chunk.text, chunk.subreddit, chunk.created_utc,
    )  # fmt: skip


def save_chunks(conn: psycopg.Connection, chunks: Sequence[Chunk]) -> Counter:
    """Upsert chunks into Postgres and delete ones no longer produced. One transaction."""
    with conn.transaction(), conn.cursor() as cur:
        before = cur.execute("SELECT count(*) FROM chunks").fetchone()[0]
        cur.executemany(UPSERT_CHUNK_IF_CHANGED, [chunk_row(c) for c in chunks])
        cur.execute(PRUNE_CHUNKS, ([c.id for c in chunks],))
        pruned = cur.rowcount
        after = cur.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return Counter(pg_chunks=after, pg_added=after - before + pruned, pg_pruned=pruned)


# ---------- 3. Qdrant ----------


def text_hash(text: str) -> str:
    """Short fingerprint of a chunk's text, stored on its Qdrant point."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def existing_hashes(client: QdrantClient, collection: str) -> dict[str, str]:
    """Point ID -> text hash, for every point already in the collection."""
    hashes: dict[str, str] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection, limit=10_000, offset=offset, with_payload=["text_hash"], with_vectors=False
        )
        hashes.update({str(p.id): (p.payload or {}).get("text_hash", "") for p in points})
        if offset is None:
            return hashes


def payload(chunk: Chunk, flair: str | None) -> dict:
    """What search filters need. No text: Postgres has it."""
    return {
        "thread_id": chunk.thread_id,
        "comment_id": chunk.comment_id,
        "chunk_type": chunk.chunk_type,
        "subreddit": chunk.subreddit,
        "flair": flair,
        "created_utc": int(chunk.created_utc.timestamp()),
        "text_hash": text_hash(chunk.text),
    }


def groups(items: Sequence, size: int) -> Iterator[Sequence]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def index_vectors(
    client: QdrantClient,
    collection: str,
    embedder: Embedder,
    chunks: Sequence[Chunk],
    flair_by_thread: dict[str, str],
    group_size: int = EMBED_GROUP,
    progress: bool = False,
) -> Counter:
    """Embed new/changed chunks into Qdrant; delete points for chunks that are gone."""
    have = existing_hashes(client, collection)
    wanted = {str(c.id) for c in chunks}

    stale = [point_id for point_id in have if point_id not in wanted]
    for batch in groups(stale, 10_000):
        client.delete(collection, points_selector=PointIdsList(points=list(batch)), wait=True)

    todo = [c for c in chunks if have.get(str(c.id)) != text_hash(c.text)]
    # Shortest first across the WHOLE job, not just within a group: every group is
    # then made of similar lengths, which is what makes embedding fast (see 6.1).
    todo.sort(key=lambda c: len(c.text))

    bar = tqdm(total=len(todo), unit="chunk", disable=not progress)
    for group in groups(todo, group_size):
        vectors = embedder.embed_documents([c.text for c in group])
        points = [
            PointStruct(
                id=str(c.id),
                vector=vector.tolist(),
                payload=payload(c, flair_by_thread.get(c.thread_id)),
            )
            for c, vector in zip(group, vectors, strict=True)
        ]
        for batch in groups(points, UPSERT_BATCH):
            client.upsert(collection, points=list(batch), wait=True)
        bar.update(len(group))  # saved: a re-run after a crash starts from here
    bar.close()

    return Counter(
        qdrant_embedded=len(todo),
        qdrant_skipped=len(chunks) - len(todo),
        qdrant_deleted=len(stale),
    )


# ---------- Main ----------


def main() -> None:
    settings = get_settings()
    started = time.monotonic()
    client = QdrantClient(url=settings.qdrant_url, timeout=60)  # big upserts: longer timeout
    ensure_collection(client, settings.qdrant_collection, settings.embed_dim)

    with connect() as conn:
        chunks, flair_by_thread = build_chunks(conn, Sizes.from_settings(settings))
        print(f"built {len(chunks):,} chunks", flush=True)
        stats = save_chunks(conn, chunks)
    print(f"postgres: {dict(stats)}", flush=True)

    stats += index_vectors(
        client, settings.qdrant_collection, get_embedder(), chunks, flair_by_thread, progress=True
    )
    points = client.count(settings.qdrant_collection, exact=True).count
    print(f"qdrant: embedded {stats['qdrant_embedded']:,}, skipped {stats['qdrant_skipped']:,}, "
          f"deleted {stats['qdrant_deleted']:,}, points now {points:,}")  # fmt: skip
    print(f"done in {(time.monotonic() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
