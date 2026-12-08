"""Tests for creating the Qdrant collection, against the real Qdrant
(using a throwaway collection name). Skipped if Qdrant isn't running."""

import uuid

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance

from reddit_rag.db.qdrant import PAYLOAD_INDEXES, ensure_collection


@pytest.fixture
def qdrant():
    client = QdrantClient(url="http://localhost:6333", timeout=2)
    try:
        client.get_collections()
    except Exception:
        pytest.skip("Qdrant not running (start it with `make up`)")
    return client


@pytest.fixture
def collection_name(qdrant):
    name = f"test_{uuid.uuid4().hex[:8]}"
    yield name
    qdrant.delete_collection(name)  # clean up even if the test failed


def test_creates_collection_with_right_settings(qdrant, collection_name):
    assert ensure_collection(qdrant, collection_name, dim=768) is True

    info = qdrant.get_collection(collection_name)
    assert info.config.params.vectors.size == 768
    assert info.config.params.vectors.distance == Distance.COSINE
    assert set(info.payload_schema) == set(PAYLOAD_INDEXES)


def test_running_twice_is_safe(qdrant, collection_name):
    ensure_collection(qdrant, collection_name, dim=768)
    assert ensure_collection(qdrant, collection_name, dim=768) is False


def test_wrong_vector_size_is_an_error(qdrant, collection_name):
    ensure_collection(qdrant, collection_name, dim=768)
    # e.g. someone switched EMBED_MODEL to bge-m3 (1024) without re-indexing
    with pytest.raises(ValueError, match="size 768"):
        ensure_collection(qdrant, collection_name, dim=1024)
