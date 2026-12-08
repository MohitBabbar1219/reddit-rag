"""Qdrant access."""

from functools import lru_cache

from qdrant_client import QdrantClient

from reddit_rag.config import get_settings


@lru_cache
def get_client() -> QdrantClient:
    """One shared client for the whole app (it's safe to reuse)."""
    return QdrantClient(url=get_settings().qdrant_url, timeout=3)


def ping() -> None:
    """Raise an error if Qdrant can't be reached."""
    get_client().get_collections()
