"""The FastAPI app. Run locally with:

uv run uvicorn reddit_rag.api.main:app --reload
"""

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from reddit_rag.db import postgres, qdrant

app = FastAPI(title="Reddit RAG")


@app.get("/health")
def health() -> JSONResponse:
    """Check that both databases are reachable.

    200 if everything is up, 503 (Service Unavailable) if anything is down,
    with the error for each failing part so it's easy to debug.
    """
    checks = {"postgres": postgres.ping, "qdrant": qdrant.ping}
    results: dict[str, str] = {}

    for name, ping in checks.items():
        try:
            ping()
            results[name] = "ok"
        except Exception as e:  # any failure means "not healthy"
            results[name] = f"error: {e}"

    healthy = all(v == "ok" for v in results.values())
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={"status": "ok" if healthy else "error", **results},
    )
