"""Turn text into vectors, locally, with FastEmbed.

The model is just config (EMBED_MODEL / EMBED_DIM). Everything else in the app
calls `get_embedder()` and never touches FastEmbed directly, so swapping the
model (task 8.6) means changing config and re-indexing, nothing more.

Two kinds of input, embedded slightly differently:
- documents: our chunks, embedded once at index time  -> embed_documents()
- queries:   the user's question, at search time      -> embed_query()
Some models expect an instruction in front of queries (see QUERY_PREFIXES).
"""

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

from reddit_rag.config import get_settings

# Instructions some models expect in front of a QUERY (never in front of documents).
# FastEmbed doesn't add these itself: its query_embed() gives the same vector as embed().
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": BGE_QUERY_PREFIX,
    "BAAI/bge-base-en-v1.5": BGE_QUERY_PREFIX,
    "BAAI/bge-large-en-v1.5": BGE_QUERY_PREFIX,
    "snowflake/snowflake-arctic-embed-m": BGE_QUERY_PREFIX,
}


class Embedder:
    def __init__(self, model, dim: int, query_prefix: str = "", batch_size: int = 32):
        """`model` is anything with FastEmbed's `embed(texts, batch_size=...)` method."""
        self.model = model
        self.dim = dim
        self.query_prefix = query_prefix
        self.batch_size = batch_size

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """One vector per text, as an array of shape (len(texts), dim), in the input order.

        Texts are embedded shortest-first: a batch is padded to its longest text,
        so mixing lengths wastes most of the work. Sorting made this ~2.7x faster
        on our chunks (6.1). We then put the vectors back in the caller's order.
        """
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_vectors = list(
            self.model.embed([texts[i] for i in order], batch_size=self.batch_size)
        )

        vectors = np.empty((len(texts), self.dim), dtype=np.float32)
        for position, original_index in enumerate(order):
            vector = sorted_vectors[position]
            if len(vector) != self.dim:
                raise ValueError(
                    f"model gave {len(vector)}-dim vectors but EMBED_DIM is {self.dim}. "
                    "Set EMBED_DIM to match EMBED_MODEL."
                )
            vectors[original_index] = vector
        return vectors

    def embed_query(self, query: str) -> np.ndarray:
        """One vector for a search query, with the model's query instruction in front."""
        return self.embed_documents([self.query_prefix + query])[0]


@lru_cache
def get_embedder() -> Embedder:
    """Load the configured model once (a few seconds) and reuse it.

    The first run downloads the model into MODEL_CACHE_DIR (67 MB for bge-small).
    """
    settings = get_settings()
    model = TextEmbedding(settings.embed_model, cache_dir=settings.model_cache_dir)
    return Embedder(
        model,
        dim=settings.embed_dim,
        query_prefix=QUERY_PREFIXES.get(settings.embed_model, ""),
    )
