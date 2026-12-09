"""Turn text into vectors: locally with FastEmbed, or with an API model via OpenRouter.

The model is just config (EMBED_MODEL / EMBED_DIM). Everything else in the app
calls `get_embedder()` and never touches FastEmbed directly, so swapping the
model (task 8.6) means changing config and re-indexing, nothing more.

Two kinds of input, embedded slightly differently:
- documents: our chunks, embedded once at index time  -> embed_documents()
- queries:   the user's question, at search time      -> embed_query()
Some models expect an instruction in front of queries (see QUERY_PREFIXES).
"""

from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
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
    # Qwen3 embedders take a one-line task description in front of queries
    "qwen/qwen3-embedding-8b": (
        "Instruct: Given a question about tech careers, retrieve Reddit posts and comments "
        "that answer it\nQuery: "
    ),
}


def make_batches(texts: Sequence[str], max_count: int, max_chars: int) -> list[list[str]]:
    """Consecutive batches of at most `max_count` texts and `max_chars` characters.

    A single text longer than `max_chars` still gets its own batch.
    """
    batches: list[list[str]] = []
    current: list[str] = []
    size = 0
    for text in texts:
        if current and (len(current) == max_count or size + len(text) > max_chars):
            batches.append(current)
            current, size = [], 0
        current.append(text)
        size += len(text)
    if current:
        batches.append(current)
    return batches


class OpenRouterModel:
    """An API embedding model with the same `embed()` shape as FastEmbed's.

    Sends up to `batch_size` texts (and `max_batch_chars` characters) per request,
    `workers` requests at once, and yields vectors in input order. Adds up the cost
    OpenRouter reports in `cost_usd`.
    """

    # Qwen3's provider answers 429 to any single request over ~50k tokens (8.6):
    # 128 of our longest chunks is ~56k. 100k chars is ~25k tokens.
    max_batch_chars = 100_000

    def __init__(self, client, model: str, dim: int, workers: int = 4):
        self.client, self.name, self.dim, self.workers = client, model, dim, workers
        self.cost_usd = 0.0

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=self.name, input=texts, dimensions=self.dim,
            extra_body={"usage": {"include": True}},
        )  # fmt: skip
        self.cost_usd += getattr(response.usage, "cost", 0) or 0
        if len(response.data) != len(texts):
            raise ValueError(f"{self.name} returned {len(response.data)} vectors for {len(texts)}")
        return [d.embedding for d in sorted(response.data, key=lambda d: d.index)]

    def embed(self, texts: Sequence[str], batch_size: int = 128) -> Iterator[list[float]]:
        batches = make_batches(texts, batch_size, self.max_batch_chars)
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for vectors in pool.map(self._embed_batch, batches):  # map keeps the order
                yield from vectors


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

    def embed_document(self, text: str) -> np.ndarray:
        """One vector for one text embedded like a chunk: no query instruction (HyDE, 9.2)."""
        return self.embed_documents([text])[0]

    def embed_query(self, query: str) -> np.ndarray:
        """One vector for a search query, with the model's query instruction in front."""
        return self.embed_documents([self.query_prefix + query])[0]


@lru_cache
def get_embedder() -> Embedder:
    """Load the configured model once and reuse it.

    FastEmbed: the first run downloads the model into MODEL_CACHE_DIR (67 MB for bge-small).
    OpenRouter: nothing to load; each call is an API request (needs OPENROUTER_API_KEY).
    """
    settings = get_settings()
    prefix = QUERY_PREFIXES.get(settings.embed_model, "")
    if settings.embed_provider == "openrouter":
        from reddit_rag.llm import get_client  # only needed for API embedders

        model = OpenRouterModel(
            get_client(), settings.embed_model, settings.embed_dim, settings.embed_workers
        )
        return Embedder(model, dim=settings.embed_dim, query_prefix=prefix, batch_size=128)
    model = TextEmbedding(settings.embed_model, cache_dir=settings.model_cache_dir)
    return Embedder(model, dim=settings.embed_dim, query_prefix=prefix)
