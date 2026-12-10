# Eval results

Every eval trial, newest last: what changed, the numbers, and what we concluded.
Golden set: 117 questions (`eval/golden_set.jsonl`), each with one expected thread.

**Metrics**
- **Recall@k**: share of questions where the expected thread is in the top k threads.
- **MRR**: mean of 1/rank of the expected thread (#1 = 1.0, #2 = 0.5, not found = 0).
- **in_context**: share of questions where at least one chunk of the expected thread reaches the LLM (top 8 sources).
- **found**: share where the expected thread was retrieved at all (top 50 + top 50).
- **Faithfulness**: share of answer claims backed by some source (LLM judge).
- **Citation accuracy**: share of claims backed by the source they cite.
- **Relevance**: does the answer address the question (judge, 1–5 mapped to 0–1).

Retrieval metrics cost nothing and take seconds; answer metrics need the LLM and the judge.
Answers vary a little between runs even at temperature 0, so differences of a few points
in answer metrics may be noise.

---

## T1: First retrieval check (2026-12-09)

**Setup:** hybrid search (BM25 top 50 + semantic top 50, RRF k=60, max 3 chunks per thread,
top 8), bge-small-en-v1.5, no HyDE, no reranker. No LLM.

| | Recall@1 | Recall@10 | MRR | in_context |
|---|---|---|---|---|
| **All** | 0.59 | 0.82 | 0.68 | 0.78 |
| cscareerquestions | 0.54 | 0.78 | 0.61 | 0.71 |
| developersIndia | 0.62 | 0.85 | 0.71 | 0.82 |
| ExperiencedDevs | 0.62 | 0.84 | 0.72 | 0.81 |

**Conclusions**
- The expected thread is in the top 10 for 82% of questions and ranked #1 for 59%.
- cscareerquestions is weakest: it has the most overlapping, general discussions.
- 21 questions miss the top 10, mostly broad AI/career questions that many threads answer
  (the golden set accepts only one thread, so this partly penalises fair results).
- The gap between Recall@1 (0.59) and Recall@10 (0.82) is room for a reranker (Phase 10).

## T2: BM25 vs semantic vs hybrid (2026-12-09)

**Setup:** same as T1, but each search alone versus fused with RRF. No LLM.

| | Recall@1 | Recall@5 | Recall@10 | MRR | in_context | found |
|---|---|---|---|---|---|---|
| BM25 only | 0.53 | 0.73 | 0.76 | 0.62 | 0.74 | 0.88 |
| Semantic only | 0.49 | 0.73 | 0.79 | 0.59 | 0.73 | 0.82 |
| **Hybrid (RRF)** | **0.59** | **0.76** | **0.82** | **0.68** | **0.78** | **0.93** |

Expected thread ranked higher by BM25 in 34 questions, by semantic in 28, tied in 55.

**Conclusions**
- Hybrid beats both on every metric: MRR +0.06 over BM25 alone, Recall@1 +0.06.
- The two searches find different threads: alone they miss 12% (BM25) and 18% (semantic)
  of expected threads; together only 7%. This is why hybrid search pays off.
- BM25 is slightly better at the very top (questions keep key words like company names);
  semantic is better deeper down (Recall@10).

## T3: LLM judge check (2026-12-09)

**Setup:** T1 retrieval, answers by `z-ai/glm-5.4` (minimal reasoning), judged by
`anthropic/claude-sonnet-5.5`. 15 golden questions (every 8th). Cost: $0.27 total.

| | Value |
|---|---|
| Faithfulness | 0.78–1.0, mean ~0.93 |
| Relevance (1–5) | 3–5 |
| Judge verdicts checked by hand | 17, agree with 14 |

**Conclusions**
- The judge catches real problems: parent-comment words credited to the replier, an
  invented "US commenter", invented counts, "most/consensus" from one comment.
- It's slightly strict (twice marked close paraphrases unsupported), so faithfulness is a
  mild underestimate. Fine for comparing configurations: the same judge scores every run.
- Details in `docs/data-notes.md` ("LLM judge check").

## T4: Baseline, full run (2026-12-09) — eval run #3

**Setup:** hybrid search (BM25 50 + semantic 50, RRF k=60, max 3 chunks/thread, top 8),
bge-small-en-v1.5, **HyDE off, reranker off**. Answers: `z-ai/glm-5.4` (minimal reasoning).
Judge: `anthropic/claude-sonnet-5.5`. All 117 questions. **3.0 min, $2.24**, 1 error.

| | Recall@10 | MRR | in_context | Faithfulness | Citation acc. | Relevance | Refusals | Invalid cites |
|---|---|---|---|---|---|---|---|---|
| **All** | **0.82** | **0.68** | **0.78** | **0.91** | **0.89** | **0.77** | 0.01 | 0.00 |
| cscareerquestions | 0.78 | 0.61 | 0.71 | 0.91 | 0.89 | 0.80 | 0.00 | 0.00 |
| developersIndia | 0.85 | 0.71 | 0.82 | 0.93 | 0.90 | 0.74 | 0.03 | 0.00 |
| ExperiencedDevs | 0.84 | 0.72 | 0.81 | 0.90 | 0.88 | 0.78 | 0.00 | 0.00 |

**Judge verdicts on 1,172 claims:** 1,046 supported (89%), 26 right fact but wrong citation (2%),
100 unsupported (9%).

**Why claims were unsupported** (100 claims, grouped by the judge's reason):

| Kind | Claims |
|---|---|
| Parent comment's words credited to the replier ("Replying to:" line) | 32 |
| Guessed country or location ("a US commenter") | 18 |
| Overgeneralised ("most", "several", "consensus" from 1–2 comments) | 14 |
| Other: distorted detail, invented number | 36 |

**Does finding the right thread matter for the answer?**

| Expected thread reached the LLM? | Questions | Faithfulness | Relevance |
|---|---|---|---|
| Yes | 90 | 0.92 | 0.80 |
| No | 26 | 0.91 | 0.67 |

**Conclusions**
- **The baseline is solid:** 91% of claims are backed by a source, citations are never
  invented, and it refused only once (q061, where the expected thread ranked #13).
- **64% of unsupported claims come from three known patterns** (credited to the wrong person,
  guessed country, overgeneralised). All three are prompt issues, so a prompt change should
  lift faithfulness noticeably. That's the next answer-side trial.
- **Retrieval matters for relevance, not faithfulness:** when the right thread is missed, the
  model still stays honest (0.91) but answers the question less well (0.67 vs 0.80).
  So retrieval improvements (reranker, HyDE) should show up mainly in relevance.
- Retrieval metrics are identical to T1, as expected (same setup).
- 1 error: the judge returned no claims for q047. The runner now keeps the answer when
  judging fails, so this can be inspected next time.

## T5: Answer prompt v2 (2026-12-09) — eval run #4 vs #3

**Change:** only the answer prompt (`answer.py`), aimed at T4's three main mistakes:
- explains the source format: "Replying to:" is someone else's words, context only;
- name a country only if the source's own words mention it (and the prompt no longer
  describes r/cscareerquestions as "mostly US", which invited the guess);
- say how many ("one commenter [2]"); no "most"/"consensus" unless over half the sources say it.

Everything else as T4. 117 questions, 2.95 min, $2.27, 0 errors.

| | Faithfulness | Citation acc. | Relevance | Unsupported claims | Refusals |
|---|---|---|---|---|---|
| T4 baseline (v1) | 0.914 | 0.891 | 0.772 | 100 of 1,172 (8.5%) | 1 |
| **T5 prompt v2** | **0.950** | **0.933** | 0.748 | **57 of 1,108 (5.1%)** | 0 |

| Kind of unsupported claim | v1 | v2 |
|---|---|---|
| Parent comment's words credited to the replier | 32 | 15 |
| Guessed country | 18 | **0** |
| Overgeneralised | 14 | 6 |
| Other | 36 | 36 |

Per subreddit (faithfulness / relevance): cscareerquestions 0.93 / 0.79, developersIndia
0.96 / 0.67, ExperiencedDevs 0.95 / 0.78. Retrieval unchanged (Recall@10 0.82, MRR 0.68).

**Conclusions**
- **Keep v2.** Unsupported claims down 43% (100 → 57); guessed countries gone entirely;
  citation accuracy +4 points.
- **Relevance dipped 0.02**, mostly in developersIndia (11 answers worse, 2 better). Reading
  them: v2 more often says plainly that the sources don't explain something (e.g. q053:
  "no source gives a reason why companies hide the client"), and the relevance judge scores
  that lower. That's an honest answer, so it's an acceptable cost; other changes look like
  noise on the coarse 1–5 scale.
- "Other" mistakes (36) are unchanged: small distortions of what a source says. Not a
  prompt-wording problem; maybe a stronger answer model or more reasoning.
- **Found a reliability bug:** GLM occasionally gets stuck repeating a word
  ("handlehandlehandle…"), 2 of 117 answers in both runs. `generate_answer` now detects
  this and retries once at temperature 0.3; re-running those questions gave clean answers.

## T6: Answer model, glm-5.4 vs deepseek-v4.1-flash (2026-12-09) — eval run #7 vs #4

**Change:** only the answer model: `deepseek/deepseek-v4.1-flash-1017` ($0.0019 / $0.33 per M,
default reasoning "minimal", ~270 thinking tokens per answer). Same prompt v2, retrieval, 117
questions and Sonnet judge as T5. 3.5 min, $1.80, 0 errors.

| Answer model | Faithfulness | Citation acc. | Relevance | Unsupported claims | Refusals | Answer cost / run | Avg chars |
|---|---|---|---|---|---|---|---|
| glm-5.4 (T5) | 0.950 | 0.933 | **0.748** | 57 of 1,108 | 0 | ~$0.45 | 1,559 |
| deepseek-v4.1-flash | **0.956** | **0.936** | 0.694 | 51 of 1,102 | 1 | **~$0.02** | 1,306 |

Per subreddit (faithfulness / relevance): cscareerquestions 0.96 / 0.73, developersIndia
0.95 / 0.64, ExperiencedDevs 0.95 / 0.72.

| Kind of unsupported claim | glm-5.4 | deepseek |
|---|---|---|
| Parent comment's words credited to the replier | 15 | 7 |
| Guessed country | 0 | 3 |
| Overgeneralised | 6 | 9 |
| Other | 36 | 32 |

**Conclusions**
- **Equally honest, ~20× cheaper to answer.** Faithfulness and citation accuracy are the
  same within noise.
- **Less relevant: 0.69 vs 0.75.** Relevance was lower on 31 questions and higher on 6. DeepSeek's answers
  are shorter and more often open with what the sources *don't* cover (61 vs 40 answers),
  e.g. "The sources don't name a dedicated cheap graph database, but…", where GLM leads with
  the useful options. The judge scores that as less directly answering.
- **Decision:** keep glm-5.4 as the default answer model (relevance is the user-facing
  quality). DeepSeek is a viable cheap option; a prompt tweak ("lead with what the sources
  do say") might close the gap and would be worth a trial if cost matters.
- Answer cost is a small part of eval cost: the Sonnet judge is ~$1.80 of each run.

## T7: BM25 with vs without the comment header (2026-12-09) — eval runs #8, #9

**Question:** every comment chunk starts with "Thread: <title>" (and "Replying to: <parent>"
for replies). In 7.1 one thread's title matched all its comments in BM25. Does keyword search
work better on the comment's own words only?

**Change:** migration 004 adds `chunks.body` (the chunk without that header, computed by
Postgres) to the BM25 index; `BM25_FIELD=text|body` picks which one keyword search reads.
Semantic search keeps the header either way. Retrieval only, no LLM, $0.

| | Recall@1 | Recall@5 | Recall@10 | MRR | in_context | found |
|---|---|---|---|---|---|---|
| BM25 only, with header (`text`) | **0.53** | **0.73** | **0.76** | **0.62** | **0.74** | **0.88** |
| BM25 only, without header (`body`) | 0.39 | 0.59 | 0.68 | 0.48 | 0.63 | 0.83 |
| **Hybrid, with header (current)** | **0.59** | **0.76** | **0.82** | **0.68** | **0.78** | **0.93** |
| Hybrid, without header | 0.50 | 0.74 | 0.81 | 0.61 | 0.77 | 0.91 |

Without the header, BM25 ranks the expected thread lower in 44 questions and higher in 12.

**Conclusions**
- **Keep the header** (`BM25_FIELD=text`, the default). Removing it costs 0.07 MRR in hybrid
  and 0.14 in BM25 alone.
- Why: questions are about what a thread is about, and the title says that best. Most
  comments don't repeat the title's key words ("TCS", "notice period"), so without the
  header, BM25 can only find a thread through its post chunk.
- The 7.1 problem (one thread filling the results) is already handled by the max 3 chunks
  per thread cap, so the header's downside no longer costs anything.
- The toggle stays (cheap) for later experiments, e.g. keeping "Thread:" but dropping
  "Replying to:".

## T8: Embedder, bge-small vs qwen3-embedding-8b (2026-12-09) — eval runs #8, #10

**Change:** only the embedder. `qwen/qwen3-embedding-8b` via the OpenRouter API, 1,024-dim
vectors (it can shorten its 4,096-dim output), with Qwen's query instruction
("Given a question about tech careers, retrieve Reddit posts and comments that answer it").
Its own Qdrant collection `chunks_qwen3_8b`; bge-small's `chunks` is untouched.
Embedding all 159,565 chunks (~18.6M tokens): **~$0.15**, ~15 min. Retrieval only, no LLM.

| | Recall@1 | Recall@5 | Recall@10 | MRR | in_context | found |
|---|---|---|---|---|---|---|
| Semantic only, bge-small | 0.49 | 0.73 | 0.80 | 0.59 | 0.73 | 0.82 |
| **Semantic only, qwen3-8b** | **0.67** | **0.91** | **0.96** | **0.78** | **0.91** | **0.97** |
| Hybrid, bge-small (current) | 0.59 | 0.76 | 0.82 | 0.68 | 0.78 | 0.93 |
| Hybrid, qwen3-8b | 0.62 | 0.86 | 0.94 | 0.73 | 0.90 | 0.98 |

Hybrid per subreddit (Recall@10 / MRR): cscareerquestions 0.93 / 0.65, developersIndia
0.97 / 0.72, ExperiencedDevs 0.92 / 0.83.

Semantic only: Qwen ranks the expected thread higher in 48 questions, lower in 9.
Hybrid: higher in 37, lower in 9.

**Time to embed one question** (the delay a user feels):

| | Median | p90 |
|---|---|---|
| bge-small (local) | 4 ms | 4 ms |
| qwen3-8b (API) | 1.5 s | 4.0 s |

**Conclusions**
- **Qwen3-8B is much better:** thread in the LLM's context 78% → 90% of questions (hybrid),
  Recall@10 0.82 → 0.94. Far beyond noise; the biggest gain of any trial so far.
- **Surprise: with Qwen, semantic alone beats hybrid** (MRR 0.78 vs 0.73, Recall@1 0.67 vs
  0.62). BM25 (MRR 0.62) now pulls good semantic rankings down, because RRF weighs the
  two lists equally. Hybrid still finds slightly more threads somewhere (0.98 vs 0.97).
  Next: test weighting semantic higher in RRF, or semantic only.
- **Cost of the win: latency and a dependency.** 1.5 s (up to 4 s) per question through the
  API vs 4 ms locally, and search now needs OpenRouter to be up. Answers already take
  several seconds, so it's tolerable, but worth testing a local Qwen3-0.6B.
- Indexing lessons: Qdrant rejects requests over 32 MB (now upserts 256 points at a time);
  Qwen's provider rejects any single request over ~50k tokens (now batches capped at 100k
  chars). Re-runs resume where they stopped.

## T9: RRF weights, BM25 vs semantic (2026-12-09) — eval run #11

**Change:** weighted RRF, `score = Σ weight / (k + rank)`, with `BM25_WEIGHT` and
`SEMANTIC_WEIGHT` (weight 0 skips that search). Swept BM25:semantic weights on both
embedders; each search ran once per question and the cached lists were re-fused, so the
sweep made no extra API calls. Retrieval only, $0.

| BM25 : semantic | bge-small R@1 | R@10 | MRR | in_context | qwen3-8b R@1 | R@10 | MRR | in_context |
|---|---|---|---|---|---|---|---|---|
| 1 : 0 (BM25 only) | 0.53 | 0.76 | 0.62 | 0.74 | 0.53 | 0.76 | 0.62 | 0.74 |
| 1 : 0.5 | 0.56 | 0.81 | 0.66 | 0.79 | 0.67 | 0.81 | 0.73 | 0.80 |
| 1 : 1 (plain RRF) | **0.59** | **0.82** | **0.68** | **0.78** | 0.62 | 0.92 | 0.73 | 0.90 |
| 1 : 1.5 | 0.57 | 0.78 | 0.66 | 0.77 | 0.64 | 0.97 | 0.75 | 0.91 |
| 1 : 2 | 0.57 | 0.78 | 0.65 | 0.76 | 0.65 | 0.97 | 0.76 | 0.92 |
| **1 : 3** | 0.56 | 0.80 | 0.65 | 0.76 | **0.68** | **0.97** | **0.78** | **0.94** |
| 1 : 5 | 0.56 | 0.80 | 0.65 | 0.76 | 0.67 | 0.96 | 0.77 | 0.91 |
| 0 : 1 (semantic only) | 0.49 | 0.80 | 0.59 | 0.73 | 0.67 | 0.96 | 0.78 | 0.91 |

**Official run #11** (qwen3-8b, 1:3): Recall@1 0.68, Recall@5 0.93, Recall@10 0.96,
MRR 0.78, in_context 0.92, found 0.98. Per subreddit (Recall@10 / MRR): cscareerquestions
0.93 / 0.74, developersIndia 0.97 / 0.75, ExperiencedDevs 0.97 / 0.86.
(It differs from the sweep's row by 1–2 questions: the API's query vectors vary slightly
from call to call.)

**Conclusions**
- **Qwen3 with semantic weighted 3×** is the best retrieval so far: the expected thread
  reaches the LLM in 92–94% of questions (bge-small baseline: 78%). It beats semantic only
  a little (in_context 0.92 vs 0.91, found 0.98 vs 0.97): BM25 still helps as a tie-breaker
  and finds a few threads semantic misses.
- **The weight should follow the embedder's strength.** With bge-small, the two searches are
  equally good, so plain 1:1 is best and weighting semantic up hurts.
- **Don't over-read the exact number.** 1.5 to 5 is a plateau that differs by a few
  questions, and it was tuned on the same 117 questions it's scored on. Read it as
  "semantic should lead, about 2–3×", not "3 is optimal".
- **Adopted as the new default** (2026-12-09): Qwen3-8B via API + semantic weight 3.
  Accepted cost: ~1.5 s (up to ~3 s) per query and an OpenRouter dependency for search.
  A local Qwen3-0.6B was considered and not pursued.

## T10: HyDE on vs off (2026-12-10) — eval runs #12, #13

**Change:** HyDE (9.1–9.4): `glm-5.3-flash` writes a 60–120 word Reddit-style answer, and
semantic search uses it (embedded as a document) instead of the question; BM25 keeps the
question. Everything else as T9 (Qwen3-8B, BM25:semantic 1:3). Retrieval only; HyDE cost
~$0.01 for 117 questions, +~2–3 s per question.

| | Recall@1 | Recall@5 | Recall@10 | MRR | in_context | found |
|---|---|---|---|---|---|---|
| **HyDE off** (run #12) | **0.68** | **0.92** | **0.97** | **0.79** | **0.93** | **0.98** |
| HyDE on (run #13) | 0.57 | 0.78 | 0.82 | 0.67 | 0.79 | 0.97 |

HyDE on: expected thread ranked lower in 37 questions, higher in 8; dropped out of the LLM's
context in 18 questions, newly in context in 1.

**Other ways of using HyDE** (fake answers generated once and reused; same fusion as the pipeline):

| Variant | Qwen3 MRR | Qwen3 in_context | bge-small MRR | bge-small in_context |
|---|---|---|---|---|
| Off (question only) | **0.78** | **0.93** | **0.68** | **0.78** |
| HyDE for semantic (9.2 design) | 0.68 | 0.81 | 0.59 | 0.74 |
| HyDE for semantic and BM25 | 0.60 | 0.75 | 0.41 | 0.56 |
| Question + HyDE as an extra list (weight 1) | 0.76 | 0.93 | 0.64 | 0.78 |
| Question + HyDE, equal weight | 0.73 | 0.89 | 0.64 | 0.78 |

**Conclusions**
- **HyDE hurts in every form, on both embedders.** Keep `HYDE_ENABLED=false`. The toggle
  stays: it's cheap, and `/search` shows the fake text for debugging.
- **Why:** HyDE helps when questions are short and vague and the embedder can't bridge
  question-style and answer-style text. Here (a) Qwen3 is trained with a query instruction
  for exactly that, and (b) our questions are specific (they name the company, level,
  situation). The fake answer invents details (Neo4j, debuggers, race conditions) that pull
  search toward *other* threads on the same broad topic. q002 shows it: #1 → #19.
- **BM25 on the fake answer is worst** (Qwen MRR 0.60): BM25 matches exact words, and
  invented words are exactly what it shouldn't match. This settles 9.2's open question.
- **Even bge-small doesn't benefit**, so it's not just "the strong embedder doesn't need it".
- Caveat: the golden questions were written by an LLM from each thread, so they're more
  specific than many real user queries. HyDE might help very short queries ("is it worth
  it?"); not measured here.

## T11: Toggle matrix, HyDE × reranker (2026-12-10) — eval runs #12–#17

**Setup:** T9/T10 retrieval (Qwen3-8B, BM25:semantic 1:3). Reranker re-scores the top 50
RRF candidates (after the per-thread cap) and keeps the top 8. Retrieval only, no judge.

| HyDE | Reranker | Run | Recall@1 | Recall@5 | Recall@10 | MRR | in_context | found |
|---|---|---|---|---|---|---|---|---|
| off | off | #12 | 0.68 | 0.92 | 0.97 | 0.785 | 0.93 | 0.98 |
| on | off | #13 | 0.57 | 0.78 | 0.82 | 0.668 | 0.79 | 0.97 |
| off | MiniLM-L6 (local) | #14 | 0.55 | 0.74 | 0.86 | 0.645 | 0.78 | 0.98 |
| on | MiniLM-L6 (local) | #15 | 0.52 | 0.75 | 0.86 | 0.625 | 0.79 | 0.96 |
| off | **qwen3-reranker-8b (API)** | #16 | **0.70** | **0.93** | **0.97** | **0.791** | **0.96** | 0.98 |
| off | cohere/rerank-5-pro (API) | #17 | 0.57 | 0.86 | 0.94 | 0.694 | 0.89 | 0.98 |

Against no reranker (run #12), per question:

| Reranker | Thread ranked higher | Lower | Dropped out of context | Newly in context |
|---|---|---|---|---|
| MiniLM-L6 | 10 | 42 | 21 | 3 |
| qwen3-reranker-8b | 21 | 21 | 1 | 4 |
| cohere/rerank-5-pro | 17 | 36 | 8 | 3 |

**Cost and speed** (qwen3-reranker-8b, measured alone on 12 questions): ~$0.002 per search
(~$2 per 1,000), +0.9 s median, up to 3.4 s. MiniLM: free, +0.3–1.4 s.

**Conclusions**
- **HyDE is retired:** worse in every combination (and in T10's variants). Stays off; the
  toggle remains only for debugging.
- **MiniLM and Cohere make Qwen3's ranking worse.** A reranker only helps if it judges
  relevance better than the first-stage ranking; Qwen3-8B with semantic-first RRF is already
  strong, and these models disagree with it more often than they correct it.
- **qwen3-reranker-8b is the only one that helps, and only a little:** MRR +0.006 (noise),
  in_context 0.93 → 0.96 (net +3 questions). It moved as many threads down as up.
  Same model family as the embedder, which likely explains why it agrees more.
- **Decision:** reranker **off by default** (the gain is within run-to-run noise and costs
  ~1 s plus a second API dependency per query). If turned on, it now uses
  qwen3-reranker-8b via the API, since that's the only option that doesn't hurt.
- Caveat: Recall@1/MRR depend on ONE expected thread per question; a reranker that prefers
  another equally good thread is scored as a miss. The answer-quality judge would show
  whether "in context 96%" turns into better answers; not run (costs ~$1.90).

## T12: Cheaper judge check, Sonnet 5.5 vs GLM 5.3 (2026-12-10)

**Question:** can `z-ai/glm-5.3` ($0.07 / $1.40 per M) replace the Sonnet judge ($2 / $10)?
**Setup:** 30 random answers from run #4 (glm-5.4 answers, already judged by Sonnet),
re-judged by GLM 5.3 with the same prompts and the exact same sources (rebuilt with run #4's
local bge-small search).

| | Sonnet 5.5 | GLM 5.3 |
|---|---|---|
| Mean faithfulness | 0.96 | 0.99 |
| Answers with an unsupported claim | 9 | 3 |
| Mean relevance | 0.71 | 0.79 |
| Relevance score identical | — | 19 of 28 |
| Failed to judge | 0 | 2 (q084 returns no claims every time) |
| Est. cost per full run | ~$1.80 | ~$0.40 |

**Conclusions**
- **Keep Sonnet** (user's decision). GLM 5.3 misses about two-thirds of the problems Sonnet
  flags (parent words credited to the replier, "most" from one comment), so faithfulness would
  read ~0.03 higher with no real improvement. That strictness is the point of the judge.
- GLM's relevance scores track Sonnet's reasonably (correlation 0.66), a bit more generous.
- Caveat: the answers were written by glm-5.4, the judge's own family, which may have
  made GLM extra lenient here.

## T13: Final baseline, Muse Ember + Qwen3 retrieval (2026-12-10) — eval run #18

**Setup (current defaults):** Qwen3-Embedding-8B, BM25:semantic 1:3, HyDE off, reranker off;
answers by `meta/muse-ember-1.1:free` (reasoning "minimal"), prompt v2; judge Sonnet 5.5.
117 questions, $1.67 (all judge; answers free), 0 errors.

| | Recall@10 | MRR | in_context | Faithfulness | Citation acc. | Relevance | Unsupported claims | Refusals |
|---|---|---|---|---|---|---|---|---|
| T5: glm-5.4, bge-small retrieval | 0.82 | 0.68 | 0.78 | 0.950 | 0.933 | 0.748 | 57 of 1,108 (5.1%) | 0 |
| **T13: Muse Ember, Qwen3 retrieval** | **0.97** | **0.78** | **0.94** | **0.962** | **0.951** | 0.744 | **34 of 972 (3.5%)** | 1 |

Per subreddit (faithfulness / relevance): cscareerquestions 0.97 / 0.79, developersIndia
0.96 / 0.69, ExperiencedDevs 0.96 / 0.75.

| Kind of unsupported claim | T5 (glm-5.4) | T13 (Muse) |
|---|---|---|
| Parent comment's words credited to the replier | 15 | 7 |
| Overgeneralised | 6 | 2 |
| Guessed country | 0 | 2 |
| Other | 36 | 23 |

**Conclusions**
- **Most faithful setup so far:** 96% of claims backed by their sources, 95% by the exact source
  cited, unsupported claims down to 3.5%. Answers cost nothing (free model).
- **Relevance didn't move (0.74 vs 0.75)** even though the right thread now reaches the answer
  model in 94% of questions instead of 78%. Per question it's a wash (29 better, 34 worse).
  Two things limit it: (a) Muse writes shorter answers (1,219 vs 1,559 chars) and often opens
  with what the sources *don't* cover ("The sources do not describe a specific strategy…"),
  which the relevance judge scores lower; (b) relevance is capped by what Reddit threads
  actually say: many questions get opinions, not a direct answer.
- Answer model and retrieval both changed since T5, so this row can't separate their effects.
- **This is the project's final measured configuration.**

---

## Planned


