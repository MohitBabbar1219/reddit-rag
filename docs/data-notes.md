# Data Notes

Findings from the Phase 3.1 spike (2026-12-08). What the data looks like and how we get it.

---

## 1. Where the data comes from

**Decision: use the Arctic Shift API, not the monthly dumps.**

| Option | What it is | Verdict |
|---|---|---|
| Monthly dumps | One file per month with **all of Reddit** (~55–80 GB compressed per month, up to 2026-10) | Sorted by time, not subreddit, so one subreddit still means downloading the whole month. Tested via TorBox streaming: works, ~17 MB/s, but ~2 TB for 3 years to keep ~1–2 GB. Fallback only. |
| Per-subreddit dump (Academic Torrents, top 40k subreddits) | One file per subreddit | Taken down (checked 2026-12-09), and only went up to end of 2024 anyway |
| **Arctic Shift API** ✅ | Search posts/comments by subreddit and date range | Covers 2005 up to **this week**. This is also what their own "download tool" uses. |

Because the API is current, we don't need a separate "gap fill" source (task 3.3). Re-running the same downloader for the latest month is enough.

- Docs: <https://github.com/ArthurHeitmann/arctic_shift/tree/master/api>
- Base URL: `https://arctic-shift.photon-reddit.com`

---

## 2. Data volume

Posts and comments per year (from the API's `time_series` endpoint):

| Subreddit | 2023 | 2024 | 2025 |
|---|---|---|---|
| r/cscareerquestions: posts | 56,236 | 52,160 | 23,794 |
| r/cscareerquestions: comments | 810,961 | 750,239 | 520,001 |
| r/ExperiencedDevs: posts | 7,198 | 10,706 | 7,751 |
| r/ExperiencedDevs: comments | 230,201 | 355,651 | 352,383 |
| r/developersIndia: posts | 46,317 | 86,851 | 97,636 |
| r/developersIndia: comments | 567,460 | 713,307 | 510,254 |
| ~~r/cscareerquestionsIN~~: posts | 120 | 519 | 1,334 |
| ~~r/cscareerquestionsIN~~: comments | 660 | 2,923 | 3,395 |

**Decision (2026-12-08): replace r/cscareerquestionsIN with r/developersIndia.** cscareerquestionsIN is ~70× smaller and most of its posts get no votes (see section 6). r/developersIndia covers the same India-specific topics with far more data, and it uses flairs.

Takeaways:
- **r/cscareerquestions and r/developersIndia are similar in size**, each ~0.6–0.9M items per year before cleaning. r/ExperiencedDevs is about half that.
- 3 years of all three ≈ 5M raw items. After cleaning it should be much smaller. We'll measure in Phase 4.
- **Download time matters.** At 100 items per request plus the API's slow-downs, 5M items is ~50,000 requests, i.e. roughly **1.5 days** at the 2026-12-09 rate (~2,500 items/min). Earlier the same API gave only ~230 items/min, so the rate changes a lot. Plan: start with a few months, and grow the range once the pipeline works end to end.

**r/developersIndia sample** (first 100 posts of Oct 2026):
- Flairs used on every post: Help (26), General (15), Career (14), I Made This (14), Suggestions (7), Resume Review (6), Interviews (3), Work-Life Balance (2), …
- "I Made This" posts are project showcases, not Q&A. Candidates to drop in Phase 4.
- 58 of 100 posts were `[removed]`: heavy moderation. Comments on removed posts may still be useful.
- 74 of 100 had score ≤ 1. Same lesson as below: the score cutoff must be set from real numbers.

---

## 3. How the API behaves

**Endpoints we use**
- `GET /api/posts/search?subreddit=X&after=<unix>&before=<unix>&sort=asc&limit=100&fields=...`
- `GET /api/comments/search?...` (same parameters)

**Paging:** there is no "next page" token. We sort by `created_utc` ascending, and ask for the next page starting from the last item's timestamp. See `iter_month()` in `ingest/download.py`.

**Rate limits / overload**
- The server returns `422 {"error": "Timeout. Maybe slow down a bit"}` or `429` when busy.
- The `X-RateLimit-Reset` header says how many seconds to wait.
- `limit=auto` (100–1000 items per page) timed out during the spike. `limit=100` worked.
- The slow-downs usually clear within a couple of seconds, so our downloader retries after 2s, doubling each time (2, 4, 8…), capped at that header's value. Waiting out the full reset every time (often ~50s) made it ~10x slower.
- It's a free service with no uptime guarantee. For big downloads, be patient.

**Scores are final after ~36 hours.** Items are archived when posted and re-fetched 36 hours later. Before that, `score` and `num_comments` are 0 or 1. Don't use data from the last 2 days.

**`fields` parameter:** lets us ask for only the fields we need (full records have ~110 fields). Not every field can be selected. Notably **`permalink` can't**, so we build it ourselves:
- Post: `/r/<subreddit>/comments/<post_id>/`
- Comment: `/r/<subreddit>/comments/<post_id>/_/<comment_id>/`

---

## 4. Fields we keep

**Posts**

| API field | Our column (`threads`) | Notes |
|---|---|---|
| `id` | `id` | base36, e.g. `1o3abc` |
| `subreddit` | `subreddit` | lower-cased by us |
| `title` | `title` | |
| `selftext` | `body` | `""` for link posts; `[removed]` / `[deleted]` if gone |
| `link_flair_text` | `flair` | `null` if none |
| `score` | `score` | |
| `num_comments` | `num_comments` | |
| `created_utc` | `created_utc` | Unix seconds → `TIMESTAMPTZ` |
| `author` | *(not stored)* | only used to drop bots like `AutoModerator` |
| `distinguished` | *(not stored)* | `"moderator"` = mod post (rules, megathreads) |
| `over_18` | *(not stored)* | NSFW flag |

**Comments**

| API field | Our column (`comments`) | Notes |
|---|---|---|
| `id` | `id` | |
| `link_id` | `thread_id` | comes as `t3_<post_id>`: strip the `t3_` |
| `parent_id` | `parent_comment_id` | `t3_...` = reply to post → `NULL`; `t1_<id>` = reply to comment → `<id>` |
| `body` | `body` | `[removed]` / `[deleted]` if gone |
| `score`, `created_utc` | same | |
| `author`, `distinguished` | *(not stored)* | for cleaning only |

---

## 5. Raw file format

- One file per subreddit, kind and month: `data/raw/<subreddit>/<posts|comments>/2026-10.jsonl.zst`
- **JSON Lines**: one JSON object per line. We can read one item at a time without loading the whole file.
- **zstd-compressed**: the same compression Arctic Shift and Pushshift use. Text compresses very well (often 5–10×).
- `data/` is git-ignored. Never commit raw data.

---

## 6. Spike sample: r/cscareerquestionsIN, Oct 2026

_Kept for reference. This subreddit was dropped afterwards (see section 2), but the lessons still apply._

First real download with `ingest/download.py`. Took 4.5 minutes (the server asked us to slow down 5 times).

| | Posts | Comments |
|---|---|---|
| Downloaded | 578 (matches the API's own monthly count) | 966 |
| Compressed file size | 147 KB | 96 KB |
| `[removed]` / `[deleted]` | 70 (12%) | 19 (2%) |
| Empty body (title-only or link post) | 203 (35%) | — |
| **Score ≤ 1** | **446 (77%)** | **802 (83%)** |
| No comments | 404 (70%) | — |
| AutoModerator | — | 0 |
| Has a flair | **0** | — |
| Replies to the post / to a comment | — | 513 / 453 |

**What this means for cleaning (Phase 4):**
- **"Drop score ≤ 1" would remove most of this subreddit.** It's a small, young community where most posts get no votes. The score cutoff needs to be per subreddit (or lower) and checked against real numbers in Phase 4.
- **No flairs at all** in r/cscareerquestionsIN, so flair filters won't help here. Need to check the other two subreddits.
- **Comments cross month boundaries:** 61 of 966 comments (6%) belong to posts from an earlier month. Cleaning must look up posts across months, not file by file.
- **Mod posts:** `distinguished` was never set this month, but keep the check.
- This subreddit alone would give us a thin dataset, which is why we switched to r/developersIndia.

---

## Cleaning profile: October 2026

Numbers behind the rules in `ingest/clean.py` (task 4.2).

| | ExperiencedDevs | developersIndia |
|---|---|---|
| Posts with removed body | 85% | 66% |
| Removed posts' title | Replaced with `[ Removed by moderator ]` | Usually kept |
| Comments on removed posts | 24% | 2% |
| Bot / mod-notice comments | ~5% (AutoModerator, expdevsmodbot, experienceddevsb) | 8% (AutoModerator) |
| Comments with score ≤ 1 | 47% | 63% |

**Why not "drop score ≤ 1"?** Score 1 is the starting score, so it often means "nobody saw it yet", not "bad". Sampling showed real answers at score 1. Short *and* unvoted is the actual junk ("please elaborate", "Whole reddit is like this."). Rule: keep if score ≥ 2, or score ≥ 1 and ≥ 100 characters.

**Bot posts are kept.** AutoModerator posts the weekly megathreads (Ask Experienced Devs, Burnout and Venting, Who's hiring), which hold ~2,000 human comments a month in ExperiencedDevs.

**After cleaning (October, before cross-month linking):**

| | Threads | Comments kept |
|---|---|---|
| ExperiencedDevs | 572 → 155 (125 with no title) | 15,790 → 11,306 |
| developersIndia | 8,626 → 1,922 | 50,864 → 25,832 |

**Open issue:** 125 of 155 ExperiencedDevs threads have no title, because the mods removed the post. The comments are still good, but a comment chunk won't say what question it answers. Deal with it in chunking (Phase 5).

**Also:** ~5% of comments belong to posts from an earlier month. Linking them across months is part of 4.3.

---

## Dump route: September 2026 cscareerquestions comments

The API run for this file was stopped; it came from the monthly dump instead (TorBox, `RC_2026-09.zst`, 52 GB) via `ingest/dump.py`. Streaming the whole month through `unzip -p | zstd -dc --long=31 | grep -F | dump.py` took **~6 minutes** locally, against ~30 min for this one file via the API.

**Cross-check:** ExperiencedDevs September comments were extracted from the same dump and compared with the API file:
- API 21,540, dump 21,553. Every API comment is in the dump, with identical text; the dump has 13 extra.
- Score matches for 98.7%. The two were captured at different times, so a few scores moved.
- Same fields and types (only key order differs).

So the two sources are interchangeable.

---

## Model choice (task 6.1)

Picked by timing and a quick quality check on the Mac (M4 Pro, CPU via FastEmbed/onnxruntime).

**Quality check used:** a post's title as the query, its body as the document to find, among 2,000 post bodies (200 queries). Not our real eval (that's Phase 8), but a fair side-by-side.

**bge-m3 is not available** in FastEmbed as a dense embedder, so the design doc's first choice was out.

### Embedders

| Model | Dims | Speed (chunks/s) | Embed all 159k chunks | recall@10 | MRR |
|---|---|---|---|---|---|
| **bge-small-en-v1.5** ✅ | 384 | 97 | ~28 min | 0.72 | 0.63 |
| bge-base-en-v1.5 | 768 | 32 | ~82 min | 0.72 | 0.63 |
| snowflake-arctic-embed-m | 768 | 61 | ~44 min | 0.74 | 0.61 |
| bge-large-en-v1.5 | 1024 | 19 | ~2.3 h | 0.76 | 0.64 |

Quality differences are within noise (±~3 points with 200 queries); speed differs 5×. **Choice: bge-small.** It's config, so bge-base can be re-checked with the real evals.

**Speed lesson:** a batch is padded to its longest text. Random batches of mixed-length chunks ran at 35/s; **sorting chunks by length first gave 97/s** (~2.7×). CoreML (Mac GPU) and extra worker processes made little difference with FastEmbed.

### Rerankers

Rerank bge-small's top 50 for each query (100 queries). Time is per query, i.e. the delay a user feels.

| Model | recall@1 | recall@8 | MRR | Time per query |
|---|---|---|---|---|
| no reranker | 0.61 | 0.80 | 0.68 | – |
| **ms-marco-MiniLM-L-6-v2** ✅ | 0.66 | 0.84 | 0.73 | 0.41 s |
| ms-marco-MiniLM-L-12-v2 | 0.65 | 0.85 | 0.72 | 0.80 s |
| jina-reranker-v1-turbo-en | 0.61 | 0.81 | 0.69 | 0.47 s |
| bge-reranker-base | 0.55 | 0.82 | 0.64 | 1.98 s |
| bge-reranker-v2-m3 (int8) | 0.65 | 0.85 | 0.74 | 5.21 s |

**Choice: ms-marco-MiniLM-L-6-v2.** Same gain as the best (+5 points recall@1) at under half a second. bge-reranker-v2-m3 is no better here and 12× slower; bge-reranker-base made results worse.

Both models read at most 512 tokens, which matches `CHUNK_MAX_CHARS=2000`.

## Manual check of /ask (task 7.9, 2026-12-09)

10 questions through the live `/ask` (glm-5.4, minimal reasoning, default settings).
Per answer: 1–3 s LLM time, $0.002–0.004.

| # | Question (type) | Result |
|---|---|---|
| 1 | Salary hike switching jobs in India, 3 YOE (India) | Good range from one comment; slightly blends "15–20% appraisal norm" with "20–30% on a switch". Ignored 3 chunks with real salary histories |
| 2 | How bad is the US new grad market (US) | Good. Balanced, flags lack of hard data |
| 3 | Senior → staff promotion (senior) | Good, well structured. Says "mostly US-based commenters": not in the sources |
| 4 | Is a master's worth it (opinions differ) | Good for/against split. **Misattribution**: cites [7] for advice that [7] only *quotes* (its "Replying to:" line) |
| 5 | Working at TCS / Infosys (specific names) | Good; says what the sources don't cover (culture, workload) |
| 6 | AI coding tools at work, r/ExperiencedDevs filter | Filter worked (8/8 from that sub). **Malformed citation** `[5][8 thread]`. "Mostly US-based": not in sources |
| 7 | "Why are you leaving?" interview answer | Good, two approaches with citations |
| 8 | Exact H-1B lottery rate for 2027 (trap) | Refused correctly, then gave related numbers with citations |
| 9 | Fix a leaking kitchen tap (out of scope) | Refused correctly. **Bug (fixed)**: worded "…that question.", so `is_refusal()` missed it |
| 10 | "layoffs" (vague, one word) | Good: picked a sensible reading, mixed US + India |

**Good**
- No invented numbers or facts found; every claim checked traced to a source.
- 0 invalid citation numbers across 10 answers.
- Refuses when it should (2/2), and says what's missing on partial answers.
- Handles disagreement, country, and filters as instructed.

**Bad / to measure in evals (Phase 8)**
1. **Quoted parent text attributed to the replier.** The "Replying to:" context line is someone else's words. Fix idea: explain that in the prompt, or mark it clearly (e.g. `(parent comment) …`).
2. **Guessed country.** Rule 5 ("say where") makes it guess "mostly US" for r/ExperiencedDevs. Fix idea: only state a country when the source says so; otherwise name the subreddit.
3. **Low-score sources.** Many cited comments have 1–2 points. Idea: score as a tie-breaker or small boost (measure first).
4. **Near-duplicate sources.** A comment and a reply that quotes it can both make the top 8 (Q4 [7]/[8]), wasting a slot.
5. **Malformed citations** like `[8 thread]` are left as raw text (rare: 1 in 10).
6. **Useful chunks ignored.** Q1 had three salary-history comments sharing one long "Replying to:" header; the model used none.

## LLM judge check (task 8.3, 2026-12-09)

Judge: `anthropic/claude-sonnet-5.5` (different family from the GLM answer model), strict JSON
schemas. 15 golden questions (every 8th): faithfulness 0.80–1.0 (mean ~0.93), relevance 3–5,
$0.27 for answering + judging all 15.

**Hand check of 17 verdicts** (all 11 "not supported" claims, 4 random "supported", 2 low relevance):
agree with 14, disagree with 2, 1 minor.
- Caught real problems: a parent comment's words credited to the replier (the 7.9 issue),
  an invented "US commenter" (guessed country), an invented "3 to 2 split" count,
  "most"/"consensus" overgeneralised from one or two comments.
- Too strict twice: a close paraphrase marked unsupported (the judge's own note said
  "mostly accurate… still close"); a "no source covers X" claim where one source partly did.
- Minor: it sometimes scores "the sources don't cover X" statements, which the prompt says
  to skip. They're nearly always marked supported, so the effect is small.
- Relevance 3s were fair: both answers said the sources lacked part of what was asked
  (no salaries for Toronto vs Berlin; no growth info for HPE).

**Verdict:** reasonable and slightly strict, so faithfulness scores are a mild underestimate.
Good enough to compare configurations, since the same judge scores every run.

**Noise:** the same question can get a different answer on another run (q065: faithfulness
0.67 → 0.82) even at temperature 0. Small differences between runs (a few points) may be noise.
