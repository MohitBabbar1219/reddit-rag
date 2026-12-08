# Data Notes

Findings from the Phase 3.1 spike (2026-12-08). What the data looks like and how we get it.

---

## 1. Where the data comes from

**Decision: use the Arctic Shift API, not the monthly dumps.**

| Option | What it is | Verdict |
|---|---|---|
| Monthly dumps | One file per month with **all of Reddit** (hundreds of GB per month) | Way too big just to pull 3 subreddits |
| Per-subreddit dump (Academic Torrents, top 40k subreddits) | One file per subreddit | Only goes up to end of 2024 |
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
| r/cscareerquestionsIN: posts | 120 | 519 | 1,334 |
| r/cscareerquestionsIN: comments | 660 | 2,923 | 3,395 |

Takeaways:
- **r/cscareerquestions is ~90% of the data.** About 1–1.5M items per year before cleaning.
- **r/cscareerquestionsIN is small**, but growing fast in 2026 (~400–580 posts/month since Aug 2026).
- For comparison, **r/developersIndia** has ~7,000–10,000 posts *per month*. If we want much more India-specific content, that's the subreddit to add. (Open question.)
- 3 years of all three ≈ 3–4M raw items. After cleaning (score ≤ 1, deleted, bots) it should be much smaller. We'll measure in Phase 4.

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
- Our downloader waits 1s between requests and backs off using that header.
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
- This subreddit alone will give us a thin dataset. Adding **r/developersIndia** is worth deciding before Phase 4.
