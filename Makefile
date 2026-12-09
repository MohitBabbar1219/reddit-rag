# Shortcuts for common commands. Run `make` or `make help` to list them.
# Each target is just a name for a longer command, so you don't have to remember it.

.DEFAULT_GOAL := help
.PHONY: help install test lint format check up down logs migrate migrate-local ingest eval

help: ## List all commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

# ---------- Local dev ----------

install: ## Install all dependencies into .venv
	uv sync

test: ## Run the tests
	uv run pytest

lint: ## Check code for errors and formatting
	uv run ruff check .
	uv run ruff format --check .

format: ## Auto-fix lint issues and format code
	uv run ruff check --fix .
	uv run ruff format .

check: lint test ## Lint + test (run before every commit)

# ---------- Docker (works after Phase 1) ----------

up: ## Rebuild our image if code changed, then start Postgres, Qdrant and the API
	docker compose up -d --build

down: ## Stop everything (data is kept in volumes)
	docker compose down

logs: ## Follow logs from all services
	docker compose logs -f

# ---------- Database ----------

migrate: ## Set up databases: apply new SQL migrations + create the Qdrant collection
	docker compose run --rm --build ingest sh -c \
		"python -m reddit_rag.db.migrate && python -m reddit_rag.db.qdrant"

migrate-local: ## Same as migrate, but run from the Mac instead of inside Docker
	uv run python -m reddit_rag.db.migrate
	uv run python -m reddit_rag.db.qdrant

# ---------- Pipeline (filled in later) ----------

ingest: ## Clean + load downloaded data into Postgres, then chunk and index it (Phases 4-6)
	uv run python -m reddit_rag.ingest.load
	uv run python -m reddit_rag.ingest.index

# make eval [MODE=retrieval] [LABEL=name] [LIMIT=10] [CONFIG="answer_model=x rrf_k=40"]
MODE ?= full
eval: ## Run the golden set and score it (MODE=retrieval: free, seconds; full: ~$2, ~10 min)
	uv run python -m reddit_rag.eval.runner --mode $(MODE) \
		$(if $(LABEL),--label "$(LABEL)") $(if $(LIMIT),--limit $(LIMIT)) \
		$(foreach c,$(CONFIG),--set $(c))
