"""Request and response shapes for the API. FastAPI validates requests against
these and shows them in the docs at /docs."""

from datetime import datetime

from pydantic import BaseModel, Field, model_validator

from reddit_rag.search.filters import Filters


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000, examples=["Can I buy out my notice period?"])
    subreddits: list[str] = Field(default=[], examples=[["developersIndia"]])
    flairs: list[str] = []
    after: datetime | None = Field(default=None, description="Created at or after (ISO 8601)")
    before: datetime | None = Field(default=None, description="Created before (ISO 8601)")
    top_k: int | None = Field(default=None, ge=1, le=50, description="Default: FINAL_TOP_K")
    hyde: bool | None = Field(
        default=None,
        description="Search with an LLM-written fake answer (HyDE, adds ~2-3 s). "
        "Default: HYDE_ENABLED",
    )
    rerank: bool | None = Field(
        default=None,
        description="Re-order the top candidates with a cross-encoder (adds ~0.3-1.4 s). "
        "Default: RERANK_ENABLED",
    )

    @model_validator(mode="after")
    def check(self):
        if not self.query.strip():
            raise ValueError("query is blank")
        self.filters()  # raises if `after` >= `before`
        return self

    def filters(self) -> Filters:
        return Filters(
            subreddits=tuple(self.subreddits), flairs=tuple(self.flairs),
            after=self.after, before=self.before,
        )  # fmt: skip


class AskRequest(SearchRequest):
    pass  # same fields as /search


class SourceOut(BaseModel):
    number: int  # [n] in the answer
    url: str
    subreddit: str
    thread_title: str
    chunk_type: str
    score: int
    created_utc: datetime
    text: str


class SearchHit(SourceOut):
    rrf_rank: int  # position after RRF (+ per-thread cap), before reranking
    rrf_score: float
    bm25_rank: int | None
    bm25_score: float | None
    semantic_rank: int | None
    semantic_score: float | None
    rerank_score: float | None  # null when the reranker was off


class SearchResponse(BaseModel):
    query: str
    candidates: int  # chunks found by either search before the final cut
    hits: list[SearchHit]
    timings_ms: dict[str, float]
    # HyDE (9.4): the fake answer semantic search used instead of the query.
    # None when HyDE was off, or when it failed (then hyde_error says why).
    hyde_text: str | None = None
    hyde_error: str | None = None
    reranked: bool = False


class Usage(BaseModel):
    model: str  # the answer model
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # answer + HyDE (if on), as charged by OpenRouter


class AskResponse(BaseModel):
    answer: str  # with [n] markers, each matching a source number
    refused: bool  # True = the sources didn't answer the question
    cited: list[int]  # source numbers the answer cites, in order of first mention
    invalid_citations: list[int]  # numbers the model made up (removed from `answer`)
    sources: list[SourceOut]  # everything the model was shown, cited or not
    usage: Usage
    timings_ms: dict[str, float]
