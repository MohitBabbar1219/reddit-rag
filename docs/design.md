# Reddit RAG: Design Doc

**Status:** Draft · **Date:** 2026-12-08 · **Author:** Mohit

---

## 1. What we're building

A question-answering system over career subreddits. You ask a question, it finds the most relevant Reddit threads and writes an answer, with citations back to the exact posts and comments.

**Goals**
- Hybrid search: BM25 (keyword) + semantic (vector), merged with RRF.
- Two optional steps we can turn on and off: **HyDE** (query expansion) and a **cross-encoder reranker**.
- Every answer cites its sources and says when sources disagree.
- An **eval harness** that measures how much each optional step actually helps.
- The whole thing runs with one `docker compose up`.

**Non-goals (for now)**
- Commercial use. Reddit data is used for non-commercial learning only.
- Real-time ingestion. A weekly refresh is enough.
- A polished UI. A simple API (and maybe a basic page) is enough.

---

## 2. Dataset

### 2.1 Subreddits

| Subreddit | Why |
|---|---|
| r/cscareerquestions | Large, global, the same questions come up again and again |
| r/ExperiencedDevs | Senior-level discussions, higher-quality answers |
| r/developersIndia | India-specific: notice periods, salaries, companies. Replaced r/cscareerquestionsIN, which turned out too small (~1.3k posts in 2025 vs ~98k here). See [data-notes.md](data-notes.md). |

Why career subreddits in general:
- Questions repeat and get detailed answers, which is what RAG needs.
- I know the domain, so I can judge whether an answer is good.
- Three subreddits means sources will disagree (e.g. US vs India advice). The system has to handle that.

**Time range:** last 2–3 years. Older career advice is out of date (the hiring market changed a lot after 2023), and it keeps the data size manageable.

### 2.2 Getting the data

The Pushshift archive is gone, and Reddit's API only returns about the latest 1,000 posts per listing. So we use two sources:

| Need | Source | Notes |
|---|---|---|
| History (bulk) | **Arctic Shift** dumps | Monthly dumps, one subreddit at a time. Compressed JSON, one record per line. About 4–6 weeks behind. |
| Last few weeks | Arctic Shift API, or the official Reddit API (PRAW) | Fills the gap since the last dump. Reddit's free tier is ~100 requests/min with OAuth, non-commercial only. |

### 2.3 Cleaning

During ingestion we drop:
- `[deleted]` and `[removed]` posts and comments
- AutoModerator and other bot comments
- Comments with score ≤ 1
- Threads with very few comments

**Raw data never goes into the git repo.** We only commit the scripts that download and process it.

---

## 3. Architecture overview

```mermaid
flowchart LR
    U[User] --> API[FastAPI app]

    subgraph Storage
        PG[(ParadeDB / Postgres<br/>full threads + BM25 index)]
        QD[(Qdrant<br/>vectors + metadata)]
    end

    subgraph Local models - FastEmbed, in-process
        EMB[Embedding model<br/>BGE]
        RR[Reranker<br/>cross-encoder]
    end

    API --> PG
    API --> QD
    API --> EMB
    API --> RR
    API --> OR[OpenRouter<br/>LLM]

    ING[Ingest job] --> PG
    ING --> QD
    ING --> EMB
```

| Component | Job |
|---|---|
| **FastAPI app** | Runs the query pipeline and serves the API |
| **ParadeDB** | Postgres with BM25 search built in. Stores full posts and comments (the source of truth) and handles keyword search. |
| **Qdrant** | Stores the embedding of each chunk plus metadata, and handles semantic search |
| **Embedding model** | Turns text into vectors. Runs locally inside the app via FastEmbed (not a separate service). |
| **Reranker** | The cross-encoder. Re-orders search results. Runs locally inside the app via FastEmbed. |
| **OpenRouter** | Hosted LLMs for HyDE, the final answer and the eval judge |
| **Ingest job** | One-off job: download → clean → chunk → embed → store |

---

## 4. Ingestion

```mermaid
flowchart LR
    A[Arctic Shift dumps<br/>+ API gap fill] --> B[Clean & filter]
    B --> C[Rebuild comment trees]
    C --> D[Chunk threads]
    D --> E[Save posts, comments,<br/>chunks to Postgres]
    D --> F[Embed chunks]
    F --> G[Save vectors +<br/>metadata to Qdrant]
```

### 4.1 Chunking

Reddit isn't a document, it's a tree. A comment like "Yes, they can't refuse that" makes no sense without the post it's replying to. So chunking is **thread-aware**:

- **Post chunk** = post title + post body
- **Comment chunk** = post title + a short snippet of the parent comment + the comment itself

This way every chunk can be understood on its own.

### 4.2 Shared IDs

Each chunk gets one ID that is used **in both stores**:
- Qdrant point ID = chunk ID
- Postgres `chunks.id` = chunk ID

That's what lets us search in Qdrant/BM25 and then fetch the full text from Postgres for citations.

### 4.3 Metadata on each Qdrant point

`subreddit`, `flair`, `created_utc`, `score`, `num_comments`, `thread_id`, `chunk_type` (post / comment), `permalink`

Fields we filter on (subreddit, flair, date) get payload indexes so queries like *"only r/developersIndia, last 12 months"* stay fast. The exact list can change as we go.

### 4.4 Postgres tables (rough)

- `threads`: id, subreddit, title, body, flair, score, created_utc, permalink
- `comments`: id, thread_id, parent_id, body, score, created_utc, permalink
- `chunks`: id, thread_id, comment_id (nullable), text, plus a **BM25 index** on `text`

---

## 5. Query pipeline

```mermaid
flowchart TD
    Q[User question] --> H{HyDE on?}
    H -- yes --> HY[LLM writes a fake answer<br/>use it as the search text]
    H -- no --> S[Use question as is]
    HY --> R
    S --> R

    subgraph R[Hybrid retrieval]
        BM[BM25 top 50<br/>ParadeDB]
        SEM[Semantic top 50<br/>Qdrant]
    end

    R --> F[Merge with RRF]
    F --> X{Reranker on?}
    X -- yes --> CE[Cross-encoder scores<br/>each chunk, re-orders]
    X -- no --> T[Keep RRF order]
    CE --> K[Top 8 chunks]
    T --> K
    K --> P[Fetch full text + links<br/>from Postgres]
    P --> L[LLM writes the answer<br/>with numbered citations]
    L --> A[Answer + sources]
```

Steps:
1. **(Optional) HyDE:** expand the question.
2. **Retrieve:** run BM25 and semantic search, 50 results each.
3. **Merge:** combine the two lists with RRF.
4. **(Optional) Rerank:** cross-encoder re-orders the merged list.
5. **Pick top 8** and fetch their full text from Postgres.
6. **Generate:** the LLM answers using only those 8 chunks, citing them as `[1]…[8]`.

---

## 6. Design decisions

### 6.1 Hybrid search: BM25 + semantic, merged with RRF

**Decision:** Run both searches and merge them with Reciprocal Rank Fusion (RRF).

**Why both?**
- **BM25** is good at exact words: company names, "notice period", "buyout", "L5", "TCS".
- **Semantic search** is good at meaning: "can my company stop me leaving early" should match "notice period buyout" even with no shared words.
- Each one catches things the other misses.

**Why RRF?** The two searches give scores on completely different scales (a BM25 score of 14.2 vs a cosine similarity of 0.81), so you can't just add them. RRF ignores the scores and only uses **rank**:

```
score(doc) = Σ  1 / (60 + rank)
```

Example:
- Doc A: #2 in BM25, #5 in semantic → 1/62 + 1/65 ≈ **0.0315**
- Doc B: #1 in BM25 only → 1/61 ≈ **0.0164**

Doc A wins. Being good in both lists beats being top in one.

We write RRF ourselves in Python (about 10 lines), so we can see it, test it, and tune it.

### 6.2 ParadeDB for keyword search and storage

**Decision:** Use ParadeDB, which is Postgres with the `pg_search` extension.

**Options considered:**

| Option | Verdict |
|---|---|
| **Elasticsearch** | Real BM25, but it's a heavy extra service (JVM, lots of memory) doing a job we can do elsewhere. Overkill here. |
| **Plain Postgres full-text search** | Easy, but its ranking (`ts_rank`) isn't BM25. It mostly counts how often words appear. |
| **Qdrant sparse vectors** | Can do BM25-style search and has built-in RRF, but the fusion happens inside Qdrant where we can't see or tune it. |
| **ParadeDB** ✅ | Real BM25 inside Postgres. One database for storage *and* keyword search. Normal SQL and `psycopg` still work. |

Why BM25 beats plain word counting:
- **Rare words count more.** "buyout" tells you more than "job".
- **Long comments don't win just by repeating a word.**

Example query:

```sql
SELECT id, pdb.score(id) AS bm25
FROM chunks
WHERE text ||| 'notice period buyout'   -- match any of these words
ORDER BY bm25 DESC
LIMIT 50;
```

**Caveat:** ParadeDB is AGPL-licensed. That's fine for a personal/portfolio project.

### 6.3 Qdrant for semantic search

**Decision:** Qdrant stores chunk vectors plus metadata.

**Why:** It's a purpose-built vector DB, it supports filtering on metadata during search, it's easy to run in Docker, and it's widely used.

### 6.4 Bi-encoder vs cross-encoder

At first I thought a cross-encoder meant "send the top 10 documents to the LLM along with the query". That's wrong. Sending documents to the LLM is just the **generation** step, which every RAG system has.

| | Bi-encoder | Cross-encoder |
|---|---|---|
| **What it does** | Embeds the query and each document **separately**, then compares vectors | Reads the query and one document **together** and outputs a relevance score |
| **Speed** | Fast. Document vectors are computed once at ingestion. | Slow. It has to run once per (query, document) pair. |
| **Accuracy** | Good | Better |
| **Where it's used** | Qdrant semantic search (searching millions of chunks) | Reranking a short list (~50 chunks) |

Example of why the reranker helps:
- Hybrid retrieval returns 50 chunks. A chunk about "notice period buyout at TCS" is at **#23** because its wording didn't match the query closely.
- The cross-encoder reads the query and each of the 50 chunks together, scores each one 0–1, and moves that chunk up to **#2**.
- The top 8 then go to the LLM.

**Decision:** Use a local cross-encoder (`ms-marco-MiniLM-L-6-v2`, picked in the 6.1 spike) as an **optional** step. With it off, the top 8 come straight from RRF.

### 6.5 HyDE (Hypothetical Document Embeddings)

**What it is:** Before searching, ask an LLM to write a fake answer to the question, then search with that fake answer instead of the question.

**Why:** Short, vague questions ("is it worth switching?") don't look like the posts that answer them. A fake answer is written in the same style and vocabulary as real Reddit answers, so it matches them better.

**Risk:** It can hurt precise questions. If you ask about "TCS notice period buyout", the fake answer may drift off-topic.

**Decision:** Make it **optional** and let the evals tell us when it helps. Later we could compare it against a "multi-query rewrite" mode.

### 6.6 LLMs through OpenRouter

**Decision:** All LLM calls go through OpenRouter, with the model name set in config.

Two model slots:

| Slot | Used for | Priority |
|---|---|---|
| `FAST_MODEL` | HyDE, query rewriting | Cheap and fast, since it runs before search |
| `ANSWER_MODEL` | Final answer, eval judge | Quality |

Starting with a GLM model; we'll check what's available on OpenRouter. Because the model name is just config, switching models is a one-line change, and the evals can compare models too.

### 6.7 Local embedding and reranking models (via FastEmbed)

**Decision:** Run the embedding model and the reranker locally, **inside our own Python process** using FastEmbed (Qdrant's lightweight embedding library).

Note: Qdrant itself does not create vectors, it only stores and searches them. FastEmbed is the piece that turns text into vectors before we send them to Qdrant.

**Why local:**
- Free, so we can re-embed the whole dataset as often as we want.
- No API dependency for ingestion, which embeds a lot of text.
- Data never leaves the machine. The only external call in the system is the LLM.

**Why FastEmbed instead of a separate model server:**
- Runs on CPU without PyTorch and works well on a Mac (Apple Silicon).
- Supports both embeddings and cross-encoder reranking.
- Two fewer containers in Docker Compose.

**Which models:** picked in the 6.1 spike (details and timings in `data-notes.md`). `bge-m3` turned out not to be available in FastEmbed. Embedder: `bge-small-en-v1.5` (384 dims): it scored the same as bge-base and bge-large on our test and is 3–5× faster. Reranker: `ms-marco-MiniLM-L-6-v2`: the same gain as the biggest rerankers at ~0.4 s per query. The model names are just config.

**Update (8.6/8.10, 2026-12-09):** the real evals replaced bge-small with **`qwen/qwen3-embedding-8b` via OpenRouter** (1,024 dims, collection `chunks_qwen3_8b`): the expected thread reaches the LLM in ~92% of questions vs 78%, with semantic weighted 3× BM25 in RRF. Trade-off: ~1.5 s (up to ~3 s) per query and a dependency on OpenRouter for search. bge-small's collection `chunks` is kept as a local fallback (see `config.py`). See `eval-results.md` T8/T9.

### 6.8 Postgres as the source of truth (citations)

**Decision:** Qdrant and BM25 only return chunk IDs. The full text, author context and permalinks always come from Postgres.

```mermaid
sequenceDiagram
    participant API
    participant Search as BM25 + Qdrant
    participant PG as Postgres
    participant LLM

    API->>Search: search(query)
    Search-->>API: chunk IDs (ranked)
    API->>PG: fetch text + permalinks for top 8 IDs
    PG-->>API: chunks
    API->>LLM: question + chunks labelled [1]..[8]
    LLM-->>API: answer with [n] markers
    API-->>API: map [n] → Reddit permalink
```

Prompt rules for the answer model:
- Only use the given sources.
- Cite every claim with `[n]`.
- If sources disagree, say so and cite both sides.
- If the sources don't answer the question, say that instead of guessing.

### 6.9 Python + FastAPI

**Decision:** Build it in Python.

**Why:** Python is the standard for AI work. Every library we need (`qdrant-client`, `psycopg`, the `openai` SDK pointed at OpenRouter, `sentence-transformers`) is Python-first. It also builds my Python experience.

### 6.10 One Docker Compose file

**Decision:** Everything runs with `docker compose up`. See section 8.

---

## 7. Evaluation

The eval harness is a test suite for the RAG system. It answers the question: **does HyDE / reranking actually make things better, and by how much?**

```mermaid
flowchart LR
    T[~100 real threads] --> G[LLM drafts a question<br/>per thread]
    G --> M[Manual check]
    M --> GS[(Golden set<br/>question → expected thread)]
    GS --> RUN[Run pipeline for<br/>each toggle combo]
    RUN --> RM[Retrieval metrics]
    RUN --> AM[Answer metrics]
    RM --> TBL[Results table]
    AM --> TBL
```

### 7.1 Golden set

Pick about 100 real threads. For each one, write a question that the thread answers. An LLM drafts the questions and I check them by hand.

Example:
- Thread `abc123`: "Company won't accept notice period buyout, what can I do?"
- Question: *"Can my employer refuse to let me buy out my notice period?"*
- Expected source: `abc123`

### 7.2 Metrics

| Metric | What it checks | Example |
|---|---|---|
| **Recall@10** | Did the expected thread appear in the top 10? | 82 of 100 questions → 0.82 |
| **MRR** | How high up it appeared (#1 = 1.0, #2 = 0.5, #4 = 0.25 …) | Averaged over all questions |
| **Faithfulness** | Is every claim in the answer backed by the retrieved chunks? Checked by an LLM judge. Catches hallucinations. | 0–1 |
| **Answer relevance** | Does the answer actually address the question? LLM judge. | 0–1 |

### 7.3 Toggle matrix

Run the golden set through every combination:

| HyDE | Rerank | Recall@10 | MRR | Faithfulness |
|---|---|---|---|---|
| off | off | ? | ? | ? |
| on | off | ? | ? | ? |
| off | on | ? | ? | ? |
| on | on | ? | ? | ? |

This table is the main output of the project. It lets us make claims like *"reranking improved recall@10 from X to Y"* backed by numbers instead of guessing.

Eval runs are saved to Postgres so we can compare runs over time (e.g. after changing chunking or models).

---

## 8. Docker Compose services

| Service | Image / build | Purpose |
|---|---|---|
| `postgres` | `paradedb/paradedb` | Storage + BM25 |
| `qdrant` | `qdrant/qdrant` | Vector search |
| `api` | built from repo | FastAPI query pipeline (embeds queries + reranks via FastEmbed) |
| `ingest` | built from repo | One-off ingestion job (embeds chunks via FastEmbed) |
| `langfuse` *(optional)* | `langfuse/langfuse` | Traces every step of each query, for debugging |

Secrets (`OPENROUTER_API_KEY`) go in a `.env` file that is git-ignored.

---

## 9. Open questions

- ~~**Which FastEmbed models.**~~ Resolved in task 6.1: bge-small-en-v1.5 + ms-marco-MiniLM-L-6-v2 (see `data-notes.md`).
- **Chunk size.** How long can a comment chunk get before we split it? Decide after looking at real data.
- **Exact metadata fields.** Start with the list in 4.3 and adjust.
- **Which GLM model** is available on OpenRouter and how it does on our evals.
- **Freshness.** Should newer posts get a ranking boost? Could be a third toggle.
- **Reddit API terms.** Check the current Data API terms before relying on it for gap filling.

---

## 10. Next steps

The full task breakdown is in [tasks.md](tasks.md). In short:

1. Scaffold the repo and `docker-compose.yml`.
2. Ingest one month of one subreddit end to end.
3. Build hybrid retrieval + RRF and check results by eye.
4. Add generation with citations.
5. Build the golden set and eval runner.
6. Add the HyDE and reranker toggles, then fill in the toggle matrix.
