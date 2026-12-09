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

---

## Planned

- **Baseline (8.5):** full run, both toggles off, `glm-5.4`.
- **Answer models (8.8):** `glm-5.4` vs a cheaper model chosen by the user.
- **BM25 without the header (8.7)**, **embedders (8.6)**, then **HyDE** and **reranker** toggles.
