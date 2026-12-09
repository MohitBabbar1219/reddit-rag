"""Cross-encoder reranking: re-score a short list of chunks against the query.

Why it can beat the searches before it: an embedder turns the query and each chunk into
vectors SEPARATELY, then compares them. A cross-encoder reads the query and the chunk
TOGETHER, word against word, so it can tell "notice period buyout at TCS" from "notice
period at TCS, no buyout". That's much slower (one model run per chunk), which is why it
only re-orders the top ~50 RRF results instead of searching everything.

Model (6.1 spike, docs/data-notes.md): ms-marco-MiniLM-L-6-v2, local via FastEmbed,
~0.4 s for 50 chunks on the Mac. It reads at most 512 tokens (~2000 chars, our max chunk).
"""

from collections.abc import Sequence
from functools import lru_cache

from fastembed.rerank.cross_encoder import TextCrossEncoder

from reddit_rag.config import get_settings


class Reranker:
    def __init__(self, model, batch_size: int = 64):
        """`model` is anything with FastEmbed's `rerank(query, documents, batch_size)` method."""
        self.model = model
        self.batch_size = batch_size

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        """One relevance score per text, in the input order. Higher = more relevant.

        Scores are raw model outputs (logits, roughly -11 to +11 for MiniLM), only
        meaningful for comparing texts against the same query.
        """
        if not texts:
            return []
        scores = [float(s) for s in self.model.rerank(query, list(texts), self.batch_size)]
        if len(scores) != len(texts):
            raise ValueError(f"reranker returned {len(scores)} scores for {len(texts)} texts")
        return scores


@lru_cache
def get_reranker() -> Reranker:
    """Load the configured cross-encoder once (a second or two) and reuse it.

    The first run downloads it into MODEL_CACHE_DIR (~90 MB for MiniLM-L-6).
    """
    settings = get_settings()
    return Reranker(TextCrossEncoder(settings.rerank_model, cache_dir=settings.model_cache_dir))
