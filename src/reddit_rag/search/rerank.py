"""Cross-encoder reranking: re-score a short list of chunks against the query.

Why it can beat the searches before it: an embedder turns the query and each chunk into
vectors SEPARATELY, then compares them. A cross-encoder reads the query and the chunk
TOGETHER, word against word, so it can tell "notice period buyout at TCS" from "notice
period at TCS, no buyout". That's much slower (one model run per chunk), which is why it
only re-orders the top ~50 RRF results instead of searching everything.

Two kinds, picked by RERANK_PROVIDER:
- "fastembed": local, ms-marco-MiniLM-L-6-v2 from the 6.1 spike (~0.8 s for 50 chunks).
  It made Qwen3's ranking worse (10.5), being a small 2019 model trained on web search.
- "openrouter": an API reranker via OpenRouter's /rerank, e.g. qwen/qwen3-reranker-8b
  or cohere/rerank-5-pro (10.5). Costs fractions of a cent per search.
"""

from collections.abc import Sequence
from functools import lru_cache

from fastembed.rerank.cross_encoder import TextCrossEncoder

from reddit_rag.config import get_settings


class OpenRouterRerankModel:
    """An API reranker with the same `rerank()` shape as FastEmbed's cross-encoder.

    One request per call (OpenRouter's /rerank takes all documents at once), sent
    through the shared OpenAI client so it gets the same timeout and retries as
    other LLM calls. Scores come back best-first with an `index`; we put them back
    in input order. Adds up the reported cost in `cost_usd`.
    """

    def __init__(self, client, model: str):
        self.client, self.name = client, model
        self.cost_usd = 0.0

    def rerank(self, query: str, documents: list[str], batch_size: int = 64) -> list[float]:
        response = self.client.post(
            "/rerank", cast_to=object,
            body={"model": self.name, "query": query, "documents": documents},
        )  # fmt: skip
        self.cost_usd += (response.get("usage") or {}).get("cost") or 0.0
        scores: list[float | None] = [None] * len(documents)
        for result in response["results"]:
            scores[result["index"]] = result["relevance_score"]
        if any(score is None for score in scores):
            raise ValueError(f"{self.name} scored {len(response['results'])} of {len(documents)}")
        return scores  # type: ignore[return-value]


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
    """Load the configured reranker once and reuse it.

    FastEmbed: the first run downloads the model into MODEL_CACHE_DIR (~90 MB for MiniLM).
    OpenRouter: nothing to load; each call is an API request (needs OPENROUTER_API_KEY).
    """
    settings = get_settings()
    if settings.rerank_provider == "openrouter":
        from reddit_rag.llm import get_client  # only needed for API rerankers

        return Reranker(OpenRouterRerankModel(get_client(), settings.rerank_model))
    return Reranker(TextCrossEncoder(settings.rerank_model, cache_dir=settings.model_cache_dir))
