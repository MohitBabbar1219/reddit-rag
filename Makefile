# Shortcuts for common commands. Run `make` or `make help` to list them.
# Each target is just a name for a longer command, so you don't have to remember it.

.DEFAULT_GOAL := help
.PHONY: help install test lint format check up down logs migrate ingest eval

help: ## List all commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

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

migrate: ## Apply new SQL files in migrations/ (Postgres must be running)
	docker compose run --rm --build ingest python -m reddit_rag.db.migrate

# ---------- Pipeline (filled in later) ----------

ingest: ## Download, clean, chunk and index data (Phases 3-6)
	@echo "Not built yet: comes in Phases 3-6"

eval: ## Run the eval golden set (Phase 8)
	@echo "Not built yet: comes in Phase 8"
