# Image for our own code. Used by both the `api` and `ingest` services.

FROM python:3.12-slim

# Copy the uv binary from its official image (same version as on the Mac).
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /bin/uv

WORKDIR /app

# UV_COMPILE_BYTECODE: pre-compile .py files so the app starts faster.
# UV_LINK_MODE=copy:   needed because the uv cache below is on a separate mount.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Step 1: install dependencies only.
# These two files change rarely, so Docker reuses this layer on most rebuilds
# and only step 2 (our code) has to run again.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# Step 2: copy our code and install it into the same environment.
COPY README.md ./
COPY src ./src
COPY migrations ./migrations
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

# Use the project's virtual environment by default.
ENV PATH="/app/.venv/bin:$PATH"

# Start the API server. 0.0.0.0 = accept connections from outside the container.
CMD ["uvicorn", "reddit_rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
