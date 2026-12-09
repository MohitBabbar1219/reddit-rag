"""Semantic search: find chunks whose MEANING is close to the query, in Qdrant.

Good when the words differ: "leaving before my notice ends" finds "early release
from notice period". Returns chunk IDs and cosine similarities (higher = closer),
best first. The text is fetched from Postgres later (task 7.4).
"""

from uuid import UUID

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, Range

from reddit_rag.config import get_settings
from reddit_rag.db.qdrant import get_client
from reddit_rag.embedding import Embedder, get_embedder
from reddit_rag.search.filters import NO_FILTERS, Filters


def qdrant_filter(filters: Filters) -> Filter | None:
    """Our Filters as a Qdrant filter. Fields match the payload written by ingest/index.py."""
    conditions = []
    if filters.subreddit_keys:
        conditions.append(
            FieldCondition(key="subreddit", match=MatchAny(any=list(filters.subreddit_keys)))
        )
    if filters.flairs:
        conditions.append(FieldCondition(key="flair", match=MatchAny(any=list(filters.flairs))))
    if filters.after or filters.before:
        conditions.append(
            FieldCondition(
                key="created_utc",
                range=Range(
                    gte=int(filters.after.timestamp()) if filters.after else None,
                    lt=int(filters.before.timestamp()) if filters.before else None,
                ),
            )
        )
    return Filter(must=conditions) if conditions else None


def semantic_search(
    query: str,
    filters: Filters = NO_FILTERS,
    k: int = 50,
    *,
    client: QdrantClient | None = None,
    embedder: Embedder | None = None,
    collection: str | None = None,
    as_document: bool = False,
) -> list[tuple[UUID, float]]:
    """Top-k chunks closest in meaning to the query.

    `as_document=True` embeds the text like a chunk, without the model's query
    instruction. For HyDE (9.2): a fake answer is a document, not a question, and
    the HyDE paper embeds it as one.

    Filters are applied INSIDE the vector search (Qdrant uses the payload
    indexes), so we always get up to k results that match the filters, not
    "top k, then filter" which could leave almost nothing.
    client/embedder/collection default to the app's configured ones; tests pass their own.
    """
    if not query.strip():
        return []
    client = client or get_client()
    embedder = embedder or get_embedder()
    collection = collection or get_settings().qdrant_collection

    hits = client.query_points(
        collection,
        query=(
            embedder.embed_document(query) if as_document else embedder.embed_query(query)
        ).tolist(),
        query_filter=qdrant_filter(filters),
        limit=k,
        with_payload=False,
    ).points
    return [(UUID(str(hit.id)), hit.score) for hit in hits]
