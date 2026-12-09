"""Tests for the index job. Uses a throwaway Postgres database and Qdrant collection,
and a fake embedder (no model download, instant)."""

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np

from reddit_rag.db.qdrant import ensure_collection
from reddit_rag.embedding import Embedder
from reddit_rag.ingest.chunk import Chunk, Sizes
from reddit_rag.ingest.index import build_chunks, index_vectors, save_chunks, text_hash
from reddit_rag.ingest.load import save_threads
from reddit_rag.ingest.threads import Thread

DIM = 4
SIZES = Sizes(context_chars=200, max_chars=2000)
T0 = 1790000000


class FakeModel:
    def __init__(self):
        self.calls = 0

    def embed(self, texts, batch_size=32):
        for text in texts:
            self.calls += 1
            yield np.array([len(text), 1.0, 2.0, 3.0])


def fake_embedder():
    return Embedder(FakeModel(), dim=DIM)


def chunk(n, text="some text"):
    return Chunk(
        thread_id="p1", comment_id=None, chunk_type="post", part=n, text=text,
        subreddit="experienceddevs", created_utc=datetime.fromtimestamp(T0, UTC),
    )  # fmt: skip


def seed_threads(conn):
    post = {
        "id": "p1", "subreddit": "ExperiencedDevs", "title": "How do you handle on-call?",
        "selftext": "We rotate weekly.", "link_flair_text": "Career/Workplace",
        "score": 10, "num_comments": 2, "created_utc": T0,
    }  # fmt: skip
    comments = [
        {"id": c, "subreddit": "ExperiencedDevs", "link_id": "t3_p1", "parent_comment_id": None,
         "body": f"Answer {c}", "score": 5, "created_utc": T0 + i}
        for i, c in enumerate(["a", "b"])
    ]  # fmt: skip
    save_threads(conn, "ExperiencedDevs", [Thread(post=post, comments=comments)])


# ---------- Postgres ----------


def test_build_chunks_from_postgres(migrated_db):
    seed_threads(migrated_db)
    chunks, flairs = build_chunks(migrated_db, SIZES)
    assert [(c.chunk_type, c.comment_id) for c in chunks] == [
        ("post", None), ("comment", "a"), ("comment", "b"),
    ]  # fmt: skip
    assert chunks[1].text == "Thread: How do you handle on-call?\n\nAnswer a"
    assert flairs == {"p1": "Career/Workplace"}


def test_save_chunks_then_rerun_changes_nothing(migrated_db):
    seed_threads(migrated_db)
    chunks, _ = build_chunks(migrated_db, SIZES)
    first = save_chunks(migrated_db, chunks)
    second = save_chunks(migrated_db, chunks)
    assert (first["pg_chunks"], first["pg_added"]) == (3, 3)
    assert (second["pg_chunks"], second["pg_added"], second["pg_pruned"]) == (3, 0, 0)


def test_save_chunks_updates_text_and_prunes_missing(migrated_db):
    seed_threads(migrated_db)
    chunks, _ = build_chunks(migrated_db, SIZES)
    save_chunks(migrated_db, chunks)

    edited = replace(chunks[0], text="new post text")
    stats = save_chunks(migrated_db, [edited, chunks[1]])  # chunks[2] no longer produced

    assert stats["pg_pruned"] == 1
    texts = dict(migrated_db.execute("SELECT id, text FROM chunks").fetchall())
    assert texts == {edited.id: "new post text", chunks[1].id: chunks[1].text}


def test_saved_chunks_are_found_by_bm25(migrated_db):
    seed_threads(migrated_db)
    chunks, _ = build_chunks(migrated_db, SIZES)
    save_chunks(migrated_db, chunks)
    hits = migrated_db.execute("SELECT id FROM chunks WHERE text ||| 'rotate'").fetchall()
    assert [h[0] for h in hits] == [chunks[0].id]  # only the post says "rotate"


# ---------- Qdrant ----------


def test_first_run_embeds_everything_with_payload(qdrant, collection_name):
    ensure_collection(qdrant, collection_name, DIM)
    chunks = [chunk(0), chunk(1, "longer text here")]
    stats = index_vectors(qdrant, collection_name, fake_embedder(), chunks, {"p1": "Career"})

    assert (stats["qdrant_embedded"], stats["qdrant_skipped"]) == (2, 0)
    point = qdrant.retrieve(collection_name, [str(chunks[1].id)], with_vectors=True)[0]
    assert point.vector[0] > 0
    assert point.payload == {
        "thread_id": "p1", "comment_id": None, "chunk_type": "post",
        "subreddit": "experienceddevs", "flair": "Career", "created_utc": T0,
        "text_hash": text_hash("longer text here"),
    }  # fmt: skip


def test_rerun_skips_unchanged_and_redoes_changed(qdrant, collection_name):
    ensure_collection(qdrant, collection_name, DIM)
    chunks = [chunk(0), chunk(1), chunk(2)]
    index_vectors(qdrant, collection_name, fake_embedder(), chunks, {})

    embedder = fake_embedder()
    chunks[1] = replace(chunks[1], text="edited")
    stats = index_vectors(qdrant, collection_name, embedder, chunks, {})

    assert (stats["qdrant_embedded"], stats["qdrant_skipped"]) == (1, 2)
    assert embedder.model.calls == 1  # only the edited chunk went through the model


def test_points_for_removed_chunks_are_deleted(qdrant, collection_name):
    ensure_collection(qdrant, collection_name, DIM)
    chunks = [chunk(0), chunk(1), chunk(2)]
    index_vectors(qdrant, collection_name, fake_embedder(), chunks, {})

    stats = index_vectors(qdrant, collection_name, fake_embedder(), chunks[:1], {})

    assert stats["qdrant_deleted"] == 2
    assert qdrant.count(collection_name, exact=True).count == 1


def test_resumes_after_a_crash(qdrant, collection_name):
    ensure_collection(qdrant, collection_name, DIM)
    chunks = [chunk(n, "x" * (n + 1)) for n in range(5)]

    class CrashAfterFirstGroup(FakeModel):
        def embed(self, texts, batch_size=32):
            if self.calls >= 2:
                raise RuntimeError("power cut")
            yield from super().embed(texts, batch_size)

    try:
        index_vectors(
            qdrant, collection_name, Embedder(CrashAfterFirstGroup(), DIM), chunks, {}, group_size=2
        )
    except RuntimeError:
        pass
    assert qdrant.count(collection_name, exact=True).count == 2  # first group was saved

    stats = index_vectors(qdrant, collection_name, fake_embedder(), chunks, {}, group_size=2)
    assert (stats["qdrant_embedded"], stats["qdrant_skipped"]) == (3, 2)
