"""Build the golden set: real questions, each answered by one known thread.

    uv run python -m reddit_rag.eval.golden draft      # -> eval/golden_draft.jsonl
    (edit eval/golden_review.json: questions to drop or reword)
    uv run python -m reddit_rag.eval.golden finalize   # -> eval/golden_set.jsonl

1. Pick threads that have a real discussion: enough comments that survived
   cleaning, some upvotes, not a weekly megathread. Spread across subreddits
   and flairs so no single topic dominates.
2. An LLM reads each thread and drafts the question someone would type that
   this thread answers, worded differently from the title (otherwise keyword
   search would find it just by matching the title, and the eval would be too easy).
3. A human reviews the draft: fix or drop bad questions, then save the kept
   ones as eval/golden_set.jsonl. The review is a file (golden_review.json),
   not hand edits to the output, so it's visible in git and re-applies cleanly.

Retrieval metrics (8.2) then check: for each question, did search find the
expected thread, and how high up?
"""

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from reddit_rag.config import get_settings
from reddit_rag.db.postgres import connect
from reddit_rag.llm import chat

EVAL_DIR = Path("eval")
DRAFT_FILE = EVAL_DIR / "golden_draft.jsonl"
REVIEW_FILE = EVAL_DIR / "golden_review.json"
GOLDEN_FILE = EVAL_DIR / "golden_set.jsonl"
GOLDEN_VIEW = EVAL_DIR / "golden_set.md"  # same thing as a table, for reading
SEED = 2026  # fixed, so the same threads are picked every time

# Threads per subreddit to DRAFT. ~25% are expected to be dropped in review,
# leaving ~100. ExperiencedDevs is smaller, but we still want it well represented.
DRAFT_COUNTS = {"cscareerquestions": 45, "developersindia": 45, "experienceddevs": 40}
MIN_KEPT_COMMENTS = 5
MIN_SCORE = 10
# Flairs where there's nothing to ask: job ads, resume images, mod posts
SKIP_FLAIRS = {"Meta", "Hire Me", "Hiring", "Referral", "Resume Review", "Freelance",
               "Events", "Code Collab"}  # fmt: skip
MEGATHREAD = re.compile(r"weekly|daily|monthly|megathread", re.IGNORECASE)

CANDIDATES_SQL = """
SELECT t.id, t.subreddit, t.title, t.body, t.flair, t.score,
       count(c.id) AS kept_comments
FROM threads t JOIN comments c ON c.thread_id = t.id
WHERE t.score >= %s AND (t.title <> '' OR length(t.body) > 200)
GROUP BY t.id
HAVING count(c.id) >= %s
ORDER BY t.id
"""


def candidates(conn: psycopg.Connection) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        rows = cur.execute(CANDIDATES_SQL, (MIN_SCORE, MIN_KEPT_COMMENTS)).fetchall()
    return [
        r for r in rows
        if (r["flair"] or "") not in SKIP_FLAIRS and not MEGATHREAD.search(r["title"])
    ]  # fmt: skip


def allocate(counts: dict[str, int], n: int) -> dict[str, int]:
    """Split n picks across flairs in proportion to sqrt(size).

    Plain proportional would give "General" most of the picks; equal shares
    would over-sample tiny flairs. sqrt is in between. Never more than a flair has.
    """
    weights = {flair: math.sqrt(c) for flair, c in counts.items()}
    total = sum(weights.values())
    shares = {f: min(counts[f], round(n * w / total)) for f, w in weights.items()}
    # Rounding can leave us a few short or over: fix using the biggest flairs
    for flair in sorted(counts, key=counts.get, reverse=True):
        diff = n - sum(shares.values())
        if diff == 0:
            break
        shares[flair] = max(0, min(counts[flair], shares[flair] + diff))
    return shares


def pick_threads(rows: list[dict], per_subreddit: dict[str, int], seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    picked = []
    for subreddit, n in per_subreddit.items():
        by_flair: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            if r["subreddit"] == subreddit:
                by_flair[r["flair"] or "(none)"].append(r)
        shares = allocate({f: len(rs) for f, rs in by_flair.items()}, n)
        for flair in sorted(by_flair):
            picked.extend(rng.sample(by_flair[flair], shares[flair]))
    return picked


# ---------- Drafting questions ----------

DRAFT_PROMPT = """You help build a test set for a search engine over Reddit career discussions \
(r/cscareerquestions, r/ExperiencedDevs, r/developersIndia).

Read the thread below and write ONE question that a real person might type into the search box, \
which this thread's comments answer well.

Rules for the question:
- 8 to 25 words, natural, like a person asking for advice.
- Stand-alone: no "OP", "this post", "the thread".
- Word it DIFFERENTLY from the title: don't reuse the title's distinctive phrases. Same meaning, \
your own words.
- Specific enough that this thread is one of the best matches (keep the key situation, \
e.g. country, seniority, company type), but no personal details like exact salaries, \
names or dates.
- It must be answered by the COMMENTS, not just asked in the post.

Set "usable" to false if there is no good question: e.g. a meme, a rant with no advice, \
a news link with only jokes, a resume image, or comments that don't answer anything.

Reply with JSON only: {"question": "...", "usable": true, "reason": "<10 words on why>"}"""


def thread_digest(conn: psycopg.Connection, thread: dict, top_comments: int = 6) -> str:
    """Title, body and the top-voted comments, trimmed so the prompt stays small."""
    comments = conn.execute(
        "SELECT body, score FROM comments WHERE thread_id = %s ORDER BY score DESC LIMIT %s",
        (thread["id"], top_comments),
    ).fetchall()
    parts = [
        f"Subreddit: r/{thread['subreddit']}  Flair: {thread['flair'] or '-'}",
        f"Title: {thread['title'] or '(removed)'}",
        f"Post: {thread['body'][:1500] or '(no text)'}",
        "Top comments:",
        *(f"- ({score} points) {body[:500]}" for body, score in comments),
    ]
    return "\n".join(parts)


def parse_json(text: str) -> dict:
    """The model's JSON, even if wrapped in ```json fences or with text around it."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON in reply: {text[:200]!r}")
    return json.loads(match.group())


def draft_question(conn: psycopg.Connection, thread: dict, model: str) -> dict:
    reply = chat(
        [{"role": "system", "content": DRAFT_PROMPT},
         {"role": "user", "content": thread_digest(conn, thread)}],
        model, max_tokens=300, temperature=0.3,
    )  # fmt: skip
    data = parse_json(reply.text)
    return {
        "thread_id": thread["id"],
        "subreddit": thread["subreddit"],
        "flair": thread["flair"],
        "title": thread["title"],
        "question": str(data.get("question", "")).strip(),
        "usable": bool(data.get("usable", False)),
        "reason": str(data.get("reason", "")),
        "cost_usd": reply.cost_usd,
    }


def draft(out: Path = DRAFT_FILE) -> None:
    if out.exists():
        sys.exit(f"{out} already exists: delete it to draft again (review edits would be lost)")
    model = get_settings().answer_model
    out.parent.mkdir(exist_ok=True)
    with connect() as conn:
        threads = pick_threads(candidates(conn), DRAFT_COUNTS)
        print(f"drafting {len(threads)} questions with {model}", flush=True)
        drafts, failed = [], 0
        for n, thread in enumerate(threads, start=1):
            try:
                drafts.append(draft_question(conn, thread, model))
            except Exception as e:  # one bad reply shouldn't lose the rest
                failed += 1
                print(f"  {thread['id']}: failed ({e})", flush=True)
            if n % 20 == 0:
                print(f"  {n}/{len(threads)}", flush=True)
    with out.open("w") as f:
        for d in drafts:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    usable = sum(d["usable"] for d in drafts)
    cost = sum(d["cost_usd"] or 0 for d in drafts)
    print(f"wrote {len(drafts)} drafts to {out}: {usable} usable, {failed} failed, ${cost:.3f}")


# ---------- Review ----------


def apply_review(drafts: list[dict], review: dict) -> list[dict]:
    """Drafts minus drops, with edits applied. Unusable drafts are dropped too.

    review = {"drop": {thread_id: reason}, "edit": {thread_id: new question}}
    """
    drop, edit = review.get("drop", {}), review.get("edit", {})
    known = {d["thread_id"] for d in drafts}
    if unknown := (set(drop) | set(edit)) - known:
        raise ValueError(f"review mentions threads not in the draft: {sorted(unknown)}")
    if both := set(drop) & set(edit):
        raise ValueError(f"both dropped and edited: {sorted(both)}")

    kept = []
    for d in drafts:
        if not d["usable"] or d["thread_id"] in drop:
            continue
        kept.append({
            "id": f"q{len(kept) + 1:03d}",
            "question": edit.get(d["thread_id"], d["question"]),
            "thread_id": d["thread_id"],
            "subreddit": d["subreddit"],
            "flair": d["flair"],
            "edited": d["thread_id"] in edit,
        })  # fmt: skip
    return kept


def opening(body: str, chars: int = 120) -> str:
    """The post's first line, cut to `chars` at a word boundary."""
    first = next((line.strip() for line in body.splitlines() if line.strip()), "")
    return first if len(first) <= chars else first[:chars].rsplit(" ", 1)[0] + "…"


def finalize() -> None:
    drafts = [json.loads(line) for line in DRAFT_FILE.open()]
    review = json.loads(REVIEW_FILE.read_text()) if REVIEW_FILE.exists() else {}
    golden = apply_review(drafts, review)
    with GOLDEN_FILE.open("w") as f:
        for row in golden:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    titles = {d["thread_id"]: d["title"] for d in drafts}
    # Mods removed some titles (mostly r/ExperiencedDevs); show the post's opening instead
    untitled = [row["thread_id"] for row in golden if not titles[row["thread_id"]]]
    with connect() as conn:
        openings = dict(
            conn.execute("SELECT id, body FROM threads WHERE id = ANY(%s)", (untitled,))
        )
    lines = [
        "# Golden set\n",
        "Generated by `golden finalize`; edit `golden_review.json`, not this.\n",
        "| id | sub | question | thread title |",
        "|---|---|---|---|",
    ]
    for row in golden:
        title = (
            titles[row["thread_id"]]
            or f"(no title; post starts:) {opening(openings.get(row['thread_id'], ''))}"
        )
        title = title.replace("|", "/")
        mark = " ✎" if row["edited"] else ""
        lines.append(
            f"| {row['id']} | {row['subreddit'][:6]} | {row['question']}{mark} | {title} |"
        )
    GOLDEN_VIEW.write_text("\n".join(lines) + "\n")
    by_sub = Counter(row["subreddit"] for row in golden)
    print(f"wrote {len(golden)} questions to {GOLDEN_FILE}: {dict(by_sub)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["draft", "finalize"])
    command = parser.parse_args().command
    draft() if command == "draft" else finalize()


if __name__ == "__main__":
    main()
