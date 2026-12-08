"""Qdrant access, and creating the collection that holds chunk vectors.

Create the collection (safe to run again):
    uv run python -m reddit_rag.db.qdrant
"""

from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

from reddit_rag.config import get_settings

# Payload fields we filter on during search. Indexing them keeps filtered search fast.
#   subreddit    exact match, e.g. only r/cscareerquestionsIN
#   flair        exact match, e.g. only "Salary" posts
#   created_utc  Unix seconds, for date ranges like "last 12 months"
PAYLOAD_INDEXES = {
    "subreddit": PayloadSchemaType.KEYWORD,
    "flair": PayloadSchemaType.KEYWORD,
    "created_utc": PayloadSchemaType.INTEGER,
}


@lru_cache
def get_client() -> QdrantClient:
    """One shared client for the whole app (it's safe to reuse)."""
    return QdrantClient(url=get_settings().qdrant_url, timeout=3)


def ping() -> None:
    """Raise an error if Qdrant can't be reached."""
    get_client().get_collections()


def ensure_collection(client: QdrantClient, name: str, dim: int) -> bool:
    """Create the collection and its payload indexes if they don't exist.

    Returns True if it was created now, False if it already existed.
    Raises if it exists with a different vector size (i.e. a different embed model).
    """
    if client.collection_exists(name):
        existing_dim = client.get_collection(name).config.params.vectors.size
        if existing_dim != dim:
            raise ValueError(
                f"Collection '{name}' has vectors of size {existing_dim}, but the embed model "
                f"needs {dim}. Delete the collection and re-index, or use a new collection name."
            )
        created = False
    else:
        client.create_collection(
            collection_name=name,
            # Cosine similarity: compares the direction of two vectors, not their length.
            # This is what BGE models are trained for.
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        created = True

    # Creating an index that already exists is a no-op, so this is safe to repeat.
    for field, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(name, field_name=field, field_schema=schema)
    return created


def main() -> None:
    settings = get_settings()
    created = ensure_collection(get_client(), settings.qdrant_collection, settings.embed_dim)
    state = "created" if created else "already exists"
    print(f"qdrant collection '{settings.qdrant_collection}' {state} (dim={settings.embed_dim})")


if __name__ == "__main__":
    main()
