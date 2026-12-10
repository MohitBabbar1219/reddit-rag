# Reddit RAG: Implementation Tasks

Companion to [design.md](design.md). Tasks are in build order. Each one has a **Done when** line, so it's clear when to move on.

**Milestones**
- **M1: End-to-end slice.** One month of one subreddit: ingest → search → answer with citations. (Phases 0–7)
- **M2: Measured.** Golden set + eval runner with baseline numbers. (Phase 8)
- **M3: Toggles.** HyDE + reranker, full toggle matrix filled in. (Phases 9–10)
- **M4: Full data + polish.** All three subreddits, 2–3 years, README with results. (Phase 11)

---

## Phase 0: Repo setup

- [x] **0.1 Project skeleton**
  - [x] Create the folder layout (below)
  - [x] `pyproject.toml` managed with `uv`, Python 3.12
  - [x] Dev tools: `ruff` (lint + format), `pytest`
  - [x] `.gitignore`: `data/`, `.env`, model caches
  - [x] `git init` + first commit
- [x] **0.2 Config**
  - [x] `config.py` using `pydantic-settings`, loaded from env
  - [x] Settings: DB URL, Qdrant URL, `OPENROUTER_API_KEY`, `FAST_MODEL`, `ANSWER_MODEL`, `EMBED_MODEL`, `RERANK_MODEL`, top-k values, RRF `k=60`
  - [x] `.env.example` with every setting (no real secrets)
- [x] **0.3 Makefile** with shortcuts: `up`, `down`, `ingest`, `test`, `eval`, `lint`

**Done when:** `uv run pytest` runs (even with zero tests) and `ruff check` passes.

```
reddit-rag/
├── docs/
├── docker-compose.yml
├── Dockerfile
├── Makefile
├── pyproject.toml
├── .env.example
├── migrations/          # SQL files
├── src/reddit_rag/
│   ├── config.py
│   ├── db/              # Postgres + Qdrant clients
│   ├── ingest/          # download, clean, chunk, index
│   ├── retrieval/       # bm25, semantic, rrf, rerank, hyde
│   ├── generation/      # prompt, llm client, citations
│   ├── api/             # FastAPI app
│   └── eval/            # golden set, metrics, runner
├── tests/
└── data/                # git-ignored
```

---

## Phase 1: Infrastructure (Docker Compose)

- [x] **1.1 Services**
  - [x] `postgres` → `paradedb/paradedb` image, named volume, healthcheck
  - [x] `qdrant` → `qdrant/qdrant` image, named volume, healthcheck
  - [x] `api` → built from repo `Dockerfile`, depends on both being healthy
  - [x] `ingest` → same image, different command, under a compose `profile` so it only runs when asked
- [x] **1.2 Dockerfile**
  - [x] Install deps with `uv`
  - [x] Mount a volume for the FastEmbed model cache so models download once
- [x] **1.3 Smoke test**
  - [x] Simple `/health` endpoint that pings Postgres and Qdrant

**Done when:** `docker compose up` brings up all three services and `/health` returns OK for both databases.

---

## Phase 2: Database schema

- [x] **2.1 Migrations**
  - [x] Plain SQL files in `migrations/`, applied in order by a small script (no heavy migration tool)
- [x] **2.2 Tables**
  - [x] `threads`: id, subreddit, title, body, flair, score, num_comments, created_utc, permalink
  - [x] `comments`: id, thread_id, parent_comment_id, body, score, created_utc, permalink
  - [x] `chunks`: id (UUID), thread_id, comment_id (nullable), chunk_type, part, text, created_utc, subreddit
- [x] **2.3 BM25 index**
  - [x] `CREATE INDEX ... USING bm25` on `chunks.text` (check syntax for the pinned ParadeDB version)
  - [x] Automated tests: stemming, ranking, exact subreddit filter, index is used (query operator is `|||` in 0.27, not `@@@`)
- [x] **2.4 Qdrant collection**
  - [x] Script to create the collection (vector size from the embed model, cosine distance)
  - [x] Payload indexes on `subreddit`, `flair`, `created_utc`

**Done when:** a fresh `docker compose up` + migrate script gives empty tables, a working BM25 index and an empty Qdrant collection.

---

## Phase 3: Data download

- [x] **3.1 Spike: Arctic Shift**
  - [x] Read the Arctic Shift docs. Finding: monthly dumps are all of Reddit; the API can page one subreddit and is current to this week, so we use the API
  - [x] Pull one month of r/cscareerquestionsIN by hand
  - [x] Note the file format, fields and volumes in `docs/data-notes.md`
- [x] **3.2 Download script**
  - [x] `ingest/download.py <subreddit> --from YYYY-MM --to YYYY-MM`
  - [x] Saves raw files to `data/raw/<subreddit>/<posts|comments>/<month>.jsonl.zst`
  - [x] Skips files already downloaded; interrupted downloads leave no half file
  - [x] Backs off when the API says to slow down
- [ ] **3.3 Keeping data current (M4)**
  - [ ] Not a separate source any more: the API is current, so re-run the downloader for the newest month
  - [ ] Skip items younger than ~36h (scores aren't final yet)

**Done when:** one month of real raw data is on disk. (Done with r/cscareerquestionsIN, which we then swapped for r/developersIndia: see `docs/data-notes.md`.)

---

## Phase 4: Clean + rebuild threads

- [x] **4.1 Streaming reader**
  - [x] Read `.zst` JSON line by line (don't load the whole file into memory): `read_jsonl_zst()` from 3.2
- [x] **4.2 Filters** (each one a small function with a unit test, in `ingest/clean.py`)
  - [x] Profile October first to pick thresholds (see data-notes.md)
  - [x] Drop `[deleted]` / `[removed]` text; blank placeholder titles like `[ Removed by moderator ]`
  - [x] Drop bot and mod-notice **comments** (AutoModerator, expdevsmodbot, experienceddevsb, `distinguished=moderator`). Bot **posts** are kept: they're the weekly megathreads
  - [x] Drop low-quality comments: keep if score ≥ 2, or score ≥ 1 and ≥ 100 chars (in config)
  - [x] Drop self-promo posts ("I Made This" flair)
  - [x] Drop threads with fewer than N surviving comments (N = 1, in config)
- [x] **4.3 Thread trees** (`ingest/threads.py`)
  - [x] Group comments by `link_id`, link each to its parent via `parent_id`
  - [x] Handle orphans (parent was filtered out): re-link to the nearest surviving ancestor, or the post if none survived
  - [x] Load all downloaded months of a subreddit together, so comments find posts from the previous month
- [x] **4.4 Load to Postgres** (`ingest/load.py`)
  - [x] Upsert threads and comments (re-running is safe)
  - [x] Prune rows the current rules no longer keep, so changing a rule and re-running leaves exactly what the new rules keep
  - [x] One transaction per subreddit: a failure writes nothing
- [x] **4.5 Stats**
  - [x] Print counts before and after each filter, to sanity-check (printed by every `ingest.load` run)

**Done when:** one month is in Postgres and the stats look sensible.

---

## Phase 5: Chunking

- [x] **5.1 Post chunks**: title + body (`ingest/chunk.py`)
  - [x] Clean the text for search only: drop `&#x200B;` fillers, replace image URLs with `[image]`, collapse blank lines. The stored post text is unchanged
  - [x] No post chunk when both title and body are gone (148 threads); their comments still get chunks
- [x] **5.2 Comment chunks**: post title + short snippet of the parent comment + the comment
  - [x] Format: `Thread: <title>` / `Replying to: <parent snippet>` / blank line / comment. Top-level comments get no "Replying to" line
  - [x] If the title was removed by mods, use the opening lines of the post body instead
  - [x] If both title and body are gone, keep the comment without the thread line
  - [x] Context lines are cut at a word boundary, max `CHUNK_CONTEXT_CHARS` (200)
- [x] **5.3 Long text**: split very long posts/comments at paragraph boundaries (max length in config)
  - [x] Max 2,000 chars per chunk (`CHUNK_MAX_CHARS`): ~512 tokens, the most bge-base and bge-reranker read
  - [x] Split between paragraphs, then sentences, then words; markdown headings stay with their section
  - [x] Each part repeats the header (title, or Thread/Replying lines)
- [x] **5.4 IDs**: deterministic UUID from (thread_id, comment_id, part number) so re-runs don't create duplicates
  - [x] UUIDv5 with a fixed namespace (`chunk_id()`), also used as the Qdrant point ID. Does not depend on the text, so an edited chunk keeps its ID
- [x] **5.5 Tests**: a fake thread fixture → expected chunks (covered while building 5.1–5.4: `tests/test_chunk.py`)
- [x] **5.6 Eyeball check**: print 20 random chunks and read them
  - Context lines work: 17/20 read fine on their own, including body-opening context for removed titles
  - Short low-information replies survive cleaning ("u working for service company?"); their header can make them match title words in BM25. Watch for this in evals (Phase 8)
  - Minor noise left in: Reddit's escaped quotes (`\>`) and duplicated link text `[url](url)`

**Done when:** `chunks` table is filled and random chunks make sense on their own.

---

## Phase 6: Embedding + indexing

- [x] **6.1 Spike: pick models**
  - [x] Check the FastEmbed supported list for `bge-m3`, `bge-base-en-v1.5` and rerankers (bge-m3: not available)
  - [x] Time embedding 1,000 chunks with each candidate on the Mac
  - [x] Write the choice + timings into `docs/data-notes.md`: **bge-small-en-v1.5** (384 dims) + **ms-marco-MiniLM-L-6-v2**
  - [x] Qdrant collection recreated at 384 dims (it was empty)
- [x] **6.2 Embedder wrapper** (`embedding.py`)
  - [x] `embed_documents(texts)` / `embed_query(text)` behind a small interface, so models can be swapped via config
  - [x] Sort texts by length before batching (2.7× faster), return vectors in the original order
  - [x] Add the model's query instruction (BGE: "Represent this sentence for searching relevant passages: "); FastEmbed doesn't
  - [x] Clear error if `EMBED_DIM` doesn't match the model
- [x] **6.3 Index job** (`ingest/index.py`)
  - [x] Build chunks from threads/comments → upsert into Postgres `chunks` (BM25) → embed → upsert to Qdrant with payload
  - [x] Only process chunks not yet in Qdrant, or whose text changed (text hash on each point): resumable
  - [x] Delete chunks/points that are no longer produced
  - [x] Progress bar + total time. Sep+Oct: 159,565 chunks in 28.4 min; a re-run with no changes takes ~10 s
- [x] **6.4 Check**
  - [x] Qdrant point count = Postgres chunk count (159,565 = 159,565)

**Done when:** one month is fully searchable in both ParadeDB and Qdrant.

---

## Phase 7: Retrieval + generation (M1)

- [x] **7.1 BM25 search**: `bm25_search(query, filters, k=50) -> [(chunk_id, score)]` (`search/bm25.py`, filters in `search/filters.py`)
  - [x] Filters: subreddits, date range, flair (flair via the thread). 6–30 ms on Sep+Oct
  - Found: the "Thread:" header repeats the title in every comment chunk, so one thread whose title matches can fill most of the top 50 (35 of 50 for "on-call rotations"). Decide a fix before/with 7.3
- [x] **7.2 Semantic search**: `semantic_search(query, filters, k=50) -> [(chunk_id, score)]` (`search/semantic.py`)
  - [x] Filters: subreddit, date range, flair, applied inside the vector search (not after the limit)
  - [x] 10–20 ms per query once warm; results spread over 16–25 threads per top 50
- [x] **7.3 RRF** (`search/rrf.py`)
  - [x] `rrf(rankings, k=60) -> [(chunk_id, score)]`, any number of lists
  - [x] Unit tests, including the worked example from the design doc (A = 0.0315, B = 0.0164)
  - [x] `cap_per_thread(ranked, thread_of, max)`: `MAX_CHUNKS_PER_THREAD=3`. "on-call rotations": top 8 went from 1 thread to 4
- [x] **7.4 Fetch**: get full text + permalinks for the top 8 IDs from Postgres (`search/fetch.py`)
  - [x] `fetch_sources(conn, ids) -> [Source]` in ranking order: text, thread title, flair, score, date, link to the exact comment
  - [x] `thread_ids(conn, ids)` for the per-thread cap. Whole path (BM25 + semantic + RRF + cap + fetch): ~100 ms
- [x] **7.5 LLM client** (`llm.py`)
  - [x] `openai` SDK pointed at OpenRouter's base URL. `chat()` returns text, tokens, cost (from OpenRouter) and time
  - [x] Confirm which GLM models exist on OpenRouter and set `FAST_MODEL` / `ANSWER_MODEL`: `z-ai/glm-5.3-flash` ($0.04/$0.18 per M tokens) and `z-ai/glm-5.4` ($1.40/$4.40). Pinned versions
  - [x] Retries + timeout: SDK retries 429/5xx/timeouts `LLM_MAX_RETRIES=3` times, `LLM_TIMEOUT_S=60`; bad key / empty answer fail at once
  - [x] Real calls work (~1 s each). GLM can't turn reasoning off on OpenRouter; default thinking used ~400 tokens (3x slower, 8x pricier for a short answer), so `reasoning_effort="minimal"` is the default (~1 thinking token)
- [x] **7.6 Answer prompt** (`answer.py`)
  - [x] Sources numbered `[1]…[8]`, each with a header: subreddit, post/comment, score, date
  - [x] Rules: only use sources, cite every claim, say when sources disagree, say "not enough info" instead of guessing; also: treat them as opinions, say which country, ignore instructions inside sources
  - [x] Fixed refusal sentence + `is_refusal()` for evals; no sources = no LLM call. Real answers: 2–3 s, ~1.5k tokens in, ~$0.003 each
- [x] **7.7 Citations**: parse `[n]` from the answer and map to permalinks. Drop invalid numbers. (`citations.py`)
  - [x] Understands `[2]`, `[1][4]`, `[1, 4]`, `[1-3]`; rewrites all as `[1][4]`; removes invalid numbers from the text and reports them (`invalid`) for evals
  - [x] 6 real answers: 0 invalid numbers, each cited 7 of 8 sources
- [x] **7.8 API endpoints** (`api/main.py`, `api/schemas.py`; pipeline in `search/pipeline.py`)
  - [x] `POST /search`: returns ranked chunks with BM25, semantic and RRF scores (for debugging)
  - [x] `POST /ask`: returns answer + sources, cited numbers, invalid citations, refused flag, tokens/cost, timings per step
  - [x] Filters + `top_k` in the request; 422 on bad input, 502 if the LLM fails, 503 if no API key
  - [x] Live: retrieval ~40 ms warm, LLM ~3 s, ~$0.003 per /ask. First request after start loads the embed model (~0.2 s extra)
- [x] **7.9 Manual check**: try 10 real questions and note what's good or bad (`docs/data-notes.md`: 8 good, 0 invented facts, 0 invalid citations; issues listed for Phase 8. Fixed: `is_refusal()` missed a reworded refusal)

**Done when (M1):** `/ask` returns a sensible, cited answer for questions about the ingested month.

---

## Phase 8: Eval harness (M2)

- [x] **8.1 Golden set** (`eval/golden.py`)
  - [x] Pick ~100 threads with good answers (mix of subreddits and flairs): 130 drafted (45/45/40), ≥5 kept comments, score ≥10, no megathreads/job ads, flairs spread by sqrt(size), fixed seed
  - [x] LLM drafts one question per thread, worded differently from the title (glm-5.4, $0.15; median 11% word overlap with the title)
  - [x] Review by hand: fix or drop bad ones. `eval/golden_review.json`: 9 unusable, 4 too generic, 2 reworded; skimmed and approved by hand (2026-12-09). Revisit after the baseline if some questions look unfair
  - [x] Save as `eval/golden_set.jsonl` (question, expected thread_id): 117 questions (41/39/37), readable in `eval/golden_set.md`
  - Known limit: only ONE expected thread per question, though other threads may answer it too. Generic questions were dropped to reduce this
- [x] **8.2 Retrieval metrics**: Recall@10 and MRR, with unit tests on tiny fake data (`eval/metrics.py`)
  - [x] Scored per THREAD (a thread's rank = its best chunk's rank); `Retrieval.thread_ranking` keeps every thread found, so Recall@10 works though only 8 chunks are kept
  - [x] Also: Recall@1/@5, `in_context` (expected thread among the chunks sent to the LLM), `found` (retrieved at all)
  - Sanity run (no LLM, 5 s): Recall@10 0.82, MRR 0.68, in_context 0.78. Official numbers come from the runner in 8.4/8.5
- [x] **8.3 Answer metrics (LLM judge)** (`eval/judge.py`, judge `JUDGE_MODEL=anthropic/claude-sonnet-5.5`)
  - [x] Faithfulness: is every claim backed by the retrieved chunks? Per-claim verdicts: supported / supported_elsewhere (wrong citation) / unsupported. Also `citation_accuracy`
  - [x] Answer relevance: does it address the question? 1–5 → 0–1, judge doesn't see the sources
  - [x] Spot-check 10 judge verdicts by hand to make sure the judge is reasonable: checked 17, agree with 14 (`docs/data-notes.md`). Slightly strict
  - Strict JSON schemas (structured outputs) after plain JSON mode broke on an unescaped quote. Refusals skip faithfulness
  - Answers vary between runs even at temperature 0: treat differences of a few points as noise
- [x] **8.4 Runner** (`eval/runner.py`, migration `003_eval_tables.sql`)
  - [x] `make eval CONFIG=...` runs the golden set through the pipeline. `CONFIG="answer_model=x rrf_k=40"` overrides settings for one run; also `MODE=retrieval` (free, ~5 s), `LABEL=`, `LIMIT=`
  - [x] Saves every run (config + per-question results + totals) to `eval_runs` / `eval_results` tables. Failed questions keep their error; the run goes on
  - [x] Prints a summary table, overall and per subreddit
  - Answers + judging run 6 questions at a time: 5 questions in 12 s, ~$0.018 per question
- [x] **8.5 Baseline**: run with both toggles off and record the numbers (`docs/eval-results.md` T4, eval run #3): Recall@10 0.82, MRR 0.68, faithfulness 0.91, citation accuracy 0.89, relevance 0.77; 3 min, $2.24
  - 64% of unsupported claims are 3 prompt issues (parent words credited to replier, guessed country, overgeneralised) → prompt fix trial
  - Runner fix: answer kept when judging fails (q047)
- [x] **8.7 BM25 without the header**: test indexing only the comment itself for keyword search (semantic keeps the Thread/Replying header), to stop one thread's title matching all its comments (found in 7.1) (T7, runs #8/#9)
  - Worse: hybrid MRR 0.68 → 0.61, BM25 alone 0.62 → 0.48. The title is what matches the question; the per-thread cap already fixed the 7.1 problem. Kept the header; `BM25_FIELD` toggle + `chunks.body` (migration 004) stay for later tests
- [x] **8.9 Answer prompt fixes**: explain "Replying to:" is the parent's words, only name a country when the source says it, no "most/consensus" from one or two comments. Re-run and compare with T4 (T5, run #4)
  - Faithfulness 0.91 → 0.95, citation accuracy 0.89 → 0.93, unsupported claims 100 → 57, guessed countries 18 → 0; relevance 0.77 → 0.75 (more honest "sources don't say"). Kept v2
  - Also: answers stuck in a repetition loop (2/117) are detected and retried once
- [x] **8.8 Answer model comparison**: run the full eval with the current `ANSWER_MODEL` (glm-5.4), then with a cheaper model **that the user picks**. Compare faithfulness, citation accuracy, relevance, refusals, cost and time; keep the cheaper one if quality holds (T6, run #7)
  - deepseek-v4.1-flash: same faithfulness (0.956 vs 0.950), relevance 0.694 vs 0.748, answers ~20× cheaper. Kept glm-5.4
  - Gemma 4 31B tried first: `:free` is rate-limited upstream; paid version needs `ANSWER_REASONING=off`
- [x] **8.6 Embedder comparison**: re-index and run the eval with 2–3 embedders (bge-small vs a bigger local model vs an API or Qwen3 model); keep the winner. Decided in 6.1: start with bge-small, let the evals pick (T8, runs #8/#10)
  - qwen3-embedding-8b (API, 1024 dims, $0.15 to index): hybrid Recall@10 0.82 → 0.94, in_context 0.78 → 0.90, MRR 0.68 → 0.73. Query embedding 1.5 s vs 4 ms. Collection `chunks_qwen3_8b`; now the default
  - With Qwen, semantic alone (MRR 0.78) beats hybrid (0.73)
- [x] **8.10 RRF weights**: with Qwen3, weight semantic above BM25 (or semantic only); pick by MRR / in_context (T9, run #11)
  - `BM25_WEIGHT` / `SEMANTIC_WEIGHT` (0 skips that search). Qwen3 best at 1:3: Recall@10 0.96, MRR 0.78, in_context 0.92 (beats semantic only slightly). bge-small best at plain 1:1. Defaults unchanged
- **Defaults now Qwen3-8B (API) + semantic weight 3** (decided 2026-12-09; local Qwen3-0.6B not pursued). bge-small collection `chunks` kept as a fallback

Every eval trial (what changed, the numbers, what we concluded) is logged as a table in `docs/eval-results.md`.

**Done when (M2):** one command produces the baseline row of the toggle matrix.

---

## Phase 9: HyDE toggle

- [x] **9.1** HyDE prompt: "write a short Reddit-style answer to this question" (`search/hyde.py`, `FAST_MODEL` glm-5.3-flash)
  - 60–120 word casual comment that keeps the question's key names; never shown to users or the answer model
  - Tried on 6 golden questions: on-topic, keeps names (eBay MTS-1, Neptune, .NET); ~$0.00007 each, **~2.7 s median** (adds to Qwen's ~1.5 s query embedding)
- [x] **9.2** Use the fake answer as search text for **semantic** search. BM25 keeps using the original question (decide after evals whether BM25 should use it too).
  - `retrieve(..., hyde=None)` (None = `HYDE_ENABLED`); fake answer embedded as a document (no Qwen query instruction, as in the HyDE paper)
  - If writing it fails, search falls back to the question; `Retrieval` keeps `hyde_text`, `hyde_error`, `hyde_cost_usd`, and a `hyde` timing
  - Spot check, 6 questions: same rank on 5, q002 worse (#1 → #19); HyDE adds ~2–3 s. Full answer in 9.5
- [x] **9.3** Toggle via request param + config default
  - `"hyde": true|false` on `/search` and `/ask` (omitted = `HYDE_ENABLED`, default off); `/ask` usage cost includes HyDE's
  - Live check: works, adds ~1.8–2.8 s (`hyde` in `timings_ms`)
- [x] **9.4** Show the generated text in the `/search` debug output
  - `/search` returns `hyde_text` (and `hyde_error` if HyDE failed); both null when HyDE is off
  - Also fixed: posts whose title mods removed now get the post's opening (≤120 chars) as `thread_title` in /search, /ask and citations, instead of an empty string
- [x] **9.5** Run evals: HyDE on vs off (T10, runs #12/#13)
  - HyDE hurts: MRR 0.785 → 0.668, in_context 0.93 → 0.79 (37 questions worse, 8 better). Also tried HyDE for BM25 (worst), HyDE as an extra list next to the question, and bge-small: off wins every time. `HYDE_ENABLED` stays false; toggle kept

**Done when:** the HyDE row of the matrix is filled in.

---

## Phase 10: Reranker toggle

- [x] **10.1** Load the cross-encoder via FastEmbed (model from the 6.1 spike)
  - `search/rerank.py`: `get_reranker()` (cached) → `Reranker.scores(query, texts)`, one score per text in input order; `RERANK_MODEL` = ms-marco-MiniLM-L-6-v2
  - Spot check, 5 golden questions × 50 real chunks: ~0.8 s median (0.3–1.1 s); top-scored chunk was from the expected thread in 4 of 5 (the 5th's thread wasn't among the 50)
- [x] **10.2** Rerank the top 50 RRF results, keep the top 8
  - `retrieve(..., rerank=None)` (None = `RERANK_ENABLED`). Per-thread cap applied before the cut to `RERANK_TOP_N` (50), so the pool spans many threads; equal scores keep RRF order
  - Hits carry `rrf_rank` and `rerank_score`; thread ranking = reranked pool, then the rest in RRF order (for Recall@10)
  - Spot check, 7 golden questions: same on 5, worse on 2 (q061 #3 → #19, q076 #2 → #9, both drop out of context); 0.3–1.4 s. Full answer in 10.5
- [x] **10.3** Toggle via request param + config default
  - `"rerank": true|false` on `/search` and `/ask` (omitted = `RERANK_ENABLED`, default off); `/search` hits show `rrf_rank` and `rerank_score`, plus a top-level `reranked`
  - Live check works. Seen once: the Qwen3 query embedding took **59 s** on /ask (API slowness, not the reranker), so API latency spikes are a real risk
- [x] **10.4** Log rerank time (it's the slow step)
  - `rerank` in `timings_ms` on /search and /ask (done in 10.2/10.3); ~0.3–1.4 s per query
- **Answer model now `meta/muse-ember-1.1:free`** (user's choice, 2026-12-10; was glm-5.4). Needs `ANSWER_REASONING=minimal` (with no setting it thinks until max_tokens and returns nothing). Smoke test: 8 golden questions in parallel, 1.6–3.4 s each, no rate limits, all citations valid. Not yet judged: answer-quality numbers in T4–T6 are for glm-5.4
- [x] **10.5** Run evals: all 4 combinations (T11, runs #12–#17)
  - HyDE: worse in every combination → retired (user, 2026-12-10), stays off
  - Local MiniLM reranker: MRR 0.785 → 0.645. API rerankers added (`RERANK_PROVIDER=openrouter`): cohere/rerank-5-pro 0.694, **qwen3-reranker-8b 0.791** (in_context 0.93 → 0.96, ~$0.002 and +0.9 s per search)
  - Reranker stays off by default (gain within noise); when on, it uses qwen3-reranker-8b

**Done when (M3):** the full toggle matrix is filled in.

---

## Phase 11: Full data + polish (M4)

- [~] **11.1** Ingest all three subreddits, last 2–3 years — **skipped** (2026-12-10): Sep–Oct 2026 (159,565 chunks) is already the size of a large company's internal docs and enough to show the method. Scaling plan (int8 quantization, download time, memory) is in `data-notes.md` / T-notes
- [~] **11.2** Gap fill to the latest week (task 3.3) — **skipped** with 11.1
- [~] **11.3** Re-run the full eval matrix on the full data — **skipped** with 11.1 (matrix already run on the current data: T11)
- [x] **11.4** README
  - [x] What it is, architecture diagram, how to run
  - [x] The results table + what I learned from it
- [ ] **11.5** Optional extras
  - [ ] Langfuse in compose for tracing
  - [ ] Simple web page for asking questions
  - [ ] Freshness boost as a third toggle
  - [ ] Weekly refresh job

**Done when (M4):** someone can clone the repo, run it and see the results table in the README.
