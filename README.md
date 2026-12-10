# Reddit RAG

Ask questions about tech careers and get answers grounded in real Reddit discussions from
r/cscareerquestions, r/ExperiencedDevs and r/developersIndia, with a numbered citation on
every claim, each linking back to the comment it came from.

The point of the project is the **evaluation harness**. Every retrieval and answer choice
(embedder, fusion weights, HyDE, rerankers, answer prompt, answer model, judge) was decided
by measuring it on a golden set, and all 12 trials are logged in
[docs/eval-results.md](docs/eval-results.md).

```text
POST /ask {"query": "Can I buy out my 90-day notice period?"}

You can request a buyout, but it's not guaranteed — it depends on your contract wording and
whether the company/HR agrees.
- One r/developersindia commenter says you can buy out whatever you can, but it depends on
  the company's HR policy [1]. Another explains buyout means paying some amount to serve a
  short or no notice period [4].
- However, two commenters stress the company has discretion: … [2] … [8].
…
+ the 8 sources, each linking to its Reddit comment
```

(A real answer from the running API, shortened.)

## Architecture

```mermaid
flowchart LR
    Q[Question] --> BM["BM25 top 50<br/>(ParadeDB)"]
    Q --> SEM["Semantic top 50<br/>(Qdrant, Qwen3-Embedding-8B)"]
    BM --> RRF["Weighted RRF<br/>BM25 1 : semantic 3"]
    SEM --> RRF
    RRF --> CAP[Max 3 chunks per thread]
    CAP --> RR{"Reranker?<br/>(off by default)"}
    RR --> TOP[Top 8 chunks]
    TOP --> LLM["Answer model<br/>cites every claim as [n]"]
    LLM --> A[Answer + sources]
```

| Piece | Choice | Why (trial) |
|---|---|---|
| Keyword search | ParadeDB (Postgres + BM25), over the chunk with its "Thread:" header | Header-free BM25 was worse: MRR 0.68 → 0.61 (T7) |
| Semantic search | Qdrant, `qwen/qwen3-embedding-8b` via OpenRouter, 1,024 dims | Thread reaches the LLM in 90% of questions vs 78% with bge-small (T8) |
| Fusion | Reciprocal Rank Fusion, semantic weighted 3× BM25 | Beat plain RRF and semantic-only (T9) |
| Diversity | At most 3 chunks per thread | Stopped one thread filling every slot (found in 7.1) |
| HyDE | Built, measured, **off** | Worse in every form tried (T10, T11) |
| Reranker | Toggle; `qwen/qwen3-reranker-8b` when on, **off** by default | Local MiniLM and Cohere made results worse; Qwen's gain was within noise (T11) |
| Answer model | `meta/muse-ember-1.1:free` via OpenRouter | Owner's choice; prompt rules from T5 |
| Eval judge | `anthropic/claude-sonnet-5.5` (a different model family) | GLM 5.3 missed ~⅔ of the problems Sonnet flags (T12) |

Stack: Python 3.12, FastAPI, ParadeDB, Qdrant, FastEmbed, OpenRouter (OpenAI SDK), Docker Compose, pytest (344 tests).

## Data

Sep–Oct 2026 from the three subreddits, via the [Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift)
API (and the monthly dumps as a fallback): **6,556 threads, 151,126 comments → 159,565 chunks**.
That's roughly the size of a large company's internal wiki, and messier: informal,
opinionated, and full of replies that quote other replies.

Cleaning drops removed/deleted text, bot and mod notices, self-promotion flairs, and comments
that are both short and unvoted (details in [docs/data-notes.md](docs/data-notes.md)). Each
comment chunk carries its context, so a reply still makes sense on its own:

```text
Thread: 60 days of notice period : extremely disrespectful but talks in a nice tone manager
Replying to: Encash in the sense you want them to pay you? I was suggesting you pay them and get relieved.

Then bear with them, be a rock. Do work at your own pace. They won't pay severance unless they decide to layoff.
```

## Evaluation

- **Golden set:** 117 questions (41 / 39 / 37 per subreddit), each drafted by an LLM from a
  sampled thread and then reviewed by hand ([eval/golden_set.md](eval/golden_set.md)).
  The expected answer is that thread.
- **Retrieval metrics** (free, no LLM): Recall@1/5/10 and MRR of the expected thread, and
  **in_context**: did that thread reach the 8 chunks the answer model sees?
- **Answer metrics** (LLM judge): **faithfulness** (share of the answer's claims backed by the
  cited sources), **citation accuracy** (backed by the source it actually cites), and
  **relevance** (1–5, scaled to 0–1). The judge was hand-checked on 17 claims first (agreed on 14).

```bash
make eval MODE=retrieval                         # retrieval only: free, ~3 min
make eval LABEL=my-trial                         # + answers + judge: ~$2, ~4 min
make eval MODE=retrieval CONFIG="semantic_weight=1 rerank_enabled=true"   # try a config
```

Every run is saved to Postgres (`eval_runs`, `eval_results`), with its config and per-question results.

## Results

**Retrieval** (117 questions, no LLM):

| Setup | Recall@1 | Recall@10 | MRR | in_context | Trial |
|---|---|---|---|---|---|
| BM25 only | 0.53 | 0.76 | 0.62 | 0.74 | T2 |
| Semantic only (bge-small) | 0.49 | 0.79 | 0.59 | 0.73 | T2 |
| Hybrid RRF, bge-small (first baseline) | 0.59 | 0.82 | 0.68 | 0.78 | T2 |
| Hybrid RRF, Qwen3-8B | 0.62 | 0.94 | 0.73 | 0.90 | T8 |
| **Hybrid, Qwen3-8B, semantic 3× (current)** | **0.68** | **0.97** | **0.79** | **0.93** | T9–T11 |
| … + HyDE | 0.57 | 0.82 | 0.67 | 0.79 | T10 |
| … + MiniLM reranker | 0.55 | 0.86 | 0.65 | 0.78 | T11 |
| … + Cohere rerank-5-pro | 0.57 | 0.94 | 0.69 | 0.89 | T11 |
| … + Qwen3-Reranker-8B | 0.70 | 0.97 | 0.79 | 0.96 | T11 |

**Answers** (judged by Sonnet 5.5):

| Retrieval | Answer setup | Faithfulness | Citation acc. | Relevance | Unsupported claims | Trial |
|---|---|---|---|---|---|---|
| bge-small | glm-5.4, prompt v1 | 0.91 | 0.89 | 0.77 | 100 / 1,172 (8.5%) | T4 |
| bge-small | glm-5.4, prompt v2 | 0.95 | 0.93 | 0.75 | 57 / 1,108 (5.1%) | T5 |
| bge-small | deepseek-v4.1-flash, prompt v2 | 0.96 | 0.94 | 0.69 | 51 / 1,102 (4.6%) | T6 |
| **Qwen3, 1:3** | **Muse Ember, prompt v2 (current)** | **0.96** | **0.95** | 0.74 | **34 / 972 (3.5%)** | T13 |

Final configuration: the right thread reaches the answer model for 94% of questions, 96% of
answer claims are backed by their sources, and no citation is ever invented. Relevance stayed
around 0.75: answers often say plainly what the threads *don't* cover, and many questions only
have opinions on Reddit, not a direct answer.

## What I learned

- **Measure before believing a technique.** HyDE and cross-encoder reranking are standard
  "make RAG better" advice. Here both made retrieval *worse* (MRR 0.79 → 0.67 and 0.65),
  because the embedder was already strong and the questions were specific. Without the eval
  harness I'd have shipped both.
- **The embedder was the biggest lever.** Swapping bge-small for Qwen3-Embedding-8B took the
  right thread from 78% to 90% of questions; nothing else came close. Once one search is much
  stronger, equal-weight fusion drags it down, so the weights have to follow (T9).
- **Keep hybrid even when semantic wins.** On this conversational data semantic search alone
  nearly matched hybrid, but BM25 still rescued a few threads, and it's what you need for
  exact identifiers (error codes, ticket IDs) in other corpora.
- **Most answer errors were fixable in the prompt.** Grouping the judge's reasons showed 64%
  of unsupported claims came from three habits: crediting a parent comment's words to the
  replier, guessing a commenter's country, and "most people say" from one comment. Naming them
  in the prompt cut unsupported claims by 43% (T5). One cause was my own prompt describing a
  subreddit as "mostly US".
- **The judge needs checking too.** A cheaper judge (GLM 5.3) looked fine but missed about
  two-thirds of the problems Sonnet caught. Its scores would have made answers look better
  than they were (T12).
- **Better retrieval didn't automatically mean more relevant answers.** Getting the right
  thread to the model went from 78% to 94% of questions, yet judged relevance stayed ~0.75:
  the limit became what the threads actually say, and how plainly the model admits gaps.
- **Trade-offs are real.** The API embedder adds ~1.5 s per query (one spike took 59 s) and
  a dependency on OpenRouter for search. bge-small's local collection is kept as a fallback.

## Run it

Needs Docker, [uv](https://docs.astral.sh/uv/), and an [OpenRouter](https://openrouter.ai) API key.

```bash
git clone git@github.com:MohitBabbar1219/reddit-rag.git && cd reddit-rag
cp .env.example .env              # then set OPENROUTER_API_KEY
make install                      # Python deps into .venv
make up                           # Postgres (ParadeDB), Qdrant and the API on :8000
make migrate-local                # tables, BM25 index, Qdrant collection
```

Download data (Arctic Shift API, resumable; one subreddit and month range at a time):

```bash
for sub in cscareerquestions ExperiencedDevs developersIndia; do
  uv run python -m reddit_rag.ingest.download $sub --from 2026-09 --to 2026-10
done
```

Clean, load, chunk and embed it (~20 min; embedding all chunks with Qwen3 costs ~$0.15):

```bash
make ingest
```

Then ask:

```bash
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"query": "Is a 90 day notice period normal?"}'
```

`POST /search` returns the ranked chunks with each one's BM25, semantic, RRF and rerank
positions, for debugging. Both endpoints take filters (`subreddits`, `flairs`, `after`,
`before`) and the toggles `hyde` and `rerank`. API docs: <http://localhost:8000/docs>.

## Repo map

| Path | What |
|---|---|
| `src/reddit_rag/ingest/` | download, dump extraction, cleaning, chunking, indexing |
| `src/reddit_rag/search/` | BM25, semantic, RRF, HyDE, reranker, the retrieval pipeline |
| `src/reddit_rag/answer.py`, `citations.py` | answer prompt and `[n]` citation parsing |
| `src/reddit_rag/eval/` | golden set builder, metrics, LLM judge, eval runner |
| `src/reddit_rag/api/` | FastAPI app |
| `docs/design.md` | design decisions and why |
| `docs/eval-results.md` | every eval trial: setup, numbers, conclusions |
| `docs/data-notes.md` | data source, volumes, cleaning, model spikes |
| `docs/tasks.md` | the build plan, task by task |
