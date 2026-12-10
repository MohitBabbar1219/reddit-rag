"""All settings for the app, in one place.

Values come from (highest priority first):
1. Real environment variables (e.g. set by Docker Compose)
2. The `.env` file in the project root
3. The defaults below

Field names map to env vars in upper case: `database_url` <- `DATABASE_URL`.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ---------- Storage ----------
    database_url: str = "postgresql://rag:rag@localhost:5432/reddit_rag"
    qdrant_url: str = "http://localhost:6333"
    # Each embed model needs its own collection: vectors from different models can't mix.
    # "chunks" holds the old bge-small vectors (kept for comparison).
    qdrant_collection: str = "chunks_qwen3_8b"

    # ---------- LLM (OpenRouter) ----------
    # Optional here so ingestion and tests work without a key.
    # Code that calls the LLM checks for it (Phase 7).
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # Picked in 7.5 (prices per million tokens, in / out, Dec 2026). Pinned versions,
    # not "latest" aliases, so eval results stay comparable over time.
    fast_model: str = "z-ai/glm-5.3-flash"  # HyDE, query rewriting ($0.04 / $0.18)
    # Final answer. Chosen by the user 2026-12-10 (was z-ai/glm-5.4, $1.40 / $4.40).
    # Free tier: no per-token cost, but OpenRouter may rate-limit it.
    answer_model: str = "meta/muse-ember-1.1:free"
    # How much the answer model thinks first. Muse Ember and GLM both need "minimal":
    # with no setting, Muse Ember thinks until it hits max_tokens and returns nothing.
    # Gemma is the opposite ("minimal" makes it think): use "off" for models like it.
    answer_reasoning: str = "minimal"  # off | minimal | low | medium | high
    # Eval judge (8.3): a different model family from the answer model, so it isn't
    # grading its own writing (LLM judges tend to prefer their own style).
    judge_model: str = "anthropic/claude-sonnet-5.5"  # ($2 / $10)
    llm_timeout_s: float = Field(default=60, gt=0)  # per attempt
    llm_max_retries: int = Field(default=3, ge=0)  # on timeouts, 429s and 5xx errors

    # ---------- Embedding + local models ----------
    # Qwen3-Embedding-8B via OpenRouter, chosen in 8.6 (docs/eval-results.md T8): thread
    # in the LLM's context 78% -> 90% vs bge-small. Costs ~1.5 s per query and needs
    # OPENROUTER_API_KEY. Local alternative (6.1's pick): EMBED_PROVIDER=fastembed
    # EMBED_MODEL=BAAI/bge-small-en-v1.5 EMBED_DIM=384 QDRANT_COLLECTION=chunks
    # SEMANTIC_WEIGHT=1.
    embed_provider: Literal["fastembed", "openrouter"] = "openrouter"
    embed_model: str = "qwen/qwen3-embedding-8b"
    # Length of each vector the embed model produces (bge-small = 384, Qwen3 up to 4096).
    # Must match the collection, or Qdrant will reject the vectors. API models that can
    # shorten their vectors (Qwen3) are asked for exactly this many.
    embed_dim: int = Field(default=1024, gt=0)
    # API embedders: requests in flight at once. Lower it if the provider returns 429s
    # (Qwen3's provider did at 8 on our longest chunks).
    embed_workers: int = Field(default=4, gt=0)
    # Reranker (used only when RERANK_ENABLED / "rerank": true). 10.5 (T11): qwen3-reranker-8b
    # via API is the only one that didn't hurt (~$0.002, +0.9 s per search). Local option:
    # RERANK_PROVIDER=fastembed RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2 (made results worse).
    rerank_provider: Literal["fastembed", "openrouter"] = "openrouter"
    rerank_model: str = "qwen/qwen3-reranker-8b"
    # Where downloaded model files are stored, so they download only once.
    # On the Mac: ./models (git-ignored). In Docker: /models (a named volume).
    model_cache_dir: str = "models"

    # ---------- Cleaning (see ingest/clean.py) ----------
    # Keep a comment if score >= this...
    clean_min_comment_score: int = 2
    # ...or if score >= 1 and it has at least this many characters.
    clean_long_comment_chars: int = Field(default=100, ge=0)
    # Keep a thread only if at least this many of its comments survive.
    clean_min_thread_comments: int = Field(default=1, ge=0)

    # ---------- Chunking (see ingest/chunk.py) ----------
    # Max length of the "Thread:" and "Replying to:" context lines in comment chunks.
    chunk_context_chars: int = Field(default=200, gt=0)
    # Max length of a whole chunk; longer posts/comments are split into parts.
    # ~2000 chars is ~512 tokens: the most bge-small and the MiniLM reranker read. Past that,
    # text is silently ignored when embedding. Revisit if 6.1 picks a longer model.
    chunk_max_chars: int = Field(default=2000, ge=500)

    # ---------- Retrieval ----------
    bm25_top_k: int = Field(default=50, gt=0)
    # Which chunk column keyword search reads (8.7): "text" includes the comment's
    # "Thread:/Replying to:" header, "body" is the comment's own words only.
    bm25_field: Literal["text", "body"] = "text"
    semantic_top_k: int = Field(default=50, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    # How much each search counts in RRF (8.10). 0 turns that search off entirely.
    # Semantic leads 3:1 because Qwen3 is the stronger search (T9). Use 1 with bge-small.
    bm25_weight: float = Field(default=1.0, ge=0)
    semantic_weight: float = Field(default=3.0, ge=0)
    final_top_k: int = Field(default=8, gt=0)  # chunks sent to the LLM
    # At most this many of the final chunks from one thread, so one thread can't fill them all
    max_chunks_per_thread: int = Field(default=3, gt=0)

    # ---------- Toggles (defaults; a request can override them) ----------
    hyde_enabled: bool = False
    rerank_enabled: bool = False
    # How many RRF candidates (after the per-thread cap) the reranker re-scores.
    # More = better chance the right chunk is in the pool, but slower (~0.8 s per 50).
    rerank_top_n: int = Field(default=50, gt=0)


@lru_cache
def get_settings() -> Settings:
    """Load settings once and reuse them everywhere."""
    return Settings()
