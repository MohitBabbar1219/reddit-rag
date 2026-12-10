"""Eval runner: put the golden set through the pipeline, score it, save it, print it.

    make eval                                      # full: retrieval + answer + judge (~$2)
    make eval MODE=retrieval                       # retrieval metrics only: free, seconds
    make eval CONFIG="answer_model=z-ai/glm-5.3-flash" LABEL=flash
    make eval LIMIT=10                             # first 10 questions, for a quick check

CONFIG overrides any setting for this run only (same names as config.py / .env).
Every run is saved to Postgres (eval_runs + eval_results) with its full config,
so runs can be compared later. Each question that fails is recorded with its
error and the run carries on.

Steps:
1. Retrieval for every question (one DB connection, fast).
2. Answer + judge, several questions at a time (LLM calls are slow but independent).
3. Summary: overall and per subreddit.
"""

import argparse
import json
import os
import time
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

import psycopg
from psycopg.types.json import Jsonb

from reddit_rag import embedding, llm
from reddit_rag.answer import generate_answer, is_refusal
from reddit_rag.citations import resolve_citations
from reddit_rag.config import Settings, get_settings
from reddit_rag.db import qdrant
from reddit_rag.db.postgres import connect
from reddit_rag.eval.golden import GOLDEN_FILE
from reddit_rag.eval.judge import judge_faithfulness, judge_relevance
from reddit_rag.eval.metrics import score_question, summarize
from reddit_rag.search import rerank
from reddit_rag.search.fetch import Source
from reddit_rag.search.pipeline import retrieve

# Settings that never affect results, or are secret: left out of the saved config
NOT_SAVED = {"openrouter_api_key", "database_url", "qdrant_url", "model_cache_dir"}


# ---------- Config ----------


def apply_overrides(overrides: Sequence[str]) -> dict[str, str]:
    """'answer_model=x' -> set ANSWER_MODEL=x for this process, then reload settings.

    Env vars beat .env, so this wins. Cached clients/models are reset so they
    pick up the new values.
    """
    parsed = {}
    for item in overrides:
        key, sep, value = item.partition("=")
        key = key.strip().lower()
        if not sep or key not in Settings.model_fields:
            raise SystemExit(f"bad override {item!r}: use name=value with a name from config.py")
        parsed[key] = value.strip()
    for key, value in parsed.items():
        os.environ[key.upper()] = value
    for cached in (
        get_settings,
        llm.get_client,
        embedding.get_embedder,
        qdrant.get_client,
        rerank.get_reranker,
    ):
        cached.cache_clear()
    get_settings()  # fail now, not mid-run, if a value is invalid
    return parsed


def config_snapshot(settings: Settings) -> dict:
    return {k: v for k, v in settings.model_dump(mode="json").items() if k not in NOT_SAVED}


# ---------- Running ----------


def load_golden(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in path.open() if line.strip()]
    return rows[:limit] if limit else rows


def run_retrieval(conn: psycopg.Connection, golden: Sequence[dict]) -> list[dict]:
    """Retrieval + its metrics for every question. Keeps the sources for the answer step."""
    rows = []
    for g in golden:
        result = retrieve(conn, g["question"])
        scored = score_question(
            g["id"], g["thread_id"], result.thread_ranking,
            [s.thread_id for s in result.sources],
        )  # fmt: skip
        rows.append({
            "question_id": g["id"], "question": g["question"], "subreddit": g["subreddit"],
            "expected_thread": g["thread_id"], "rank": scored.rank,
            "in_context": scored.in_context, "retrieved_threads": result.thread_ranking[:10],
            "scored": scored, "sources": result.sources,
        })  # fmt: skip
    return rows


def answer_and_judge(question: str, sources: Sequence[Source]) -> dict:
    """Answer one question and judge the answer. Errors are returned, not raised.

    Fields are filled in as each step finishes, so if judging fails the answer
    is still saved (seen in 8.5: a judge failure hid the answer it was judging).
    """
    started = time.perf_counter()
    out: dict = {"cost_usd": 0.0, "error": None}
    try:
        reply = generate_answer(question, sources)
        cited = resolve_citations(reply.text, sources)
        out |= {
            "answer": cited.text, "refused": is_refusal(cited.text),
            "cited": [c.number for c in cited.citations], "invalid_citations": cited.invalid,
            "cost_usd": reply.cost_usd or 0.0,
        }  # fmt: skip
        faith = judge_faithfulness(cited.text, sources)
        out |= {
            "faithfulness": faith.score, "citation_accuracy": faith.citation_accuracy,
            "claims": faith.claims, "cost_usd": out["cost_usd"] + faith.cost_usd,
        }  # fmt: skip
        relevance = judge_relevance(question, cited.text)
        out |= {"relevance": relevance.score, "cost_usd": out["cost_usd"] + relevance.cost_usd}
    except Exception as e:  # one bad question shouldn't kill a $2 run
        out["error"] = f"{type(e).__name__}: {e}"[:500]
    out["seconds"] = round(time.perf_counter() - started, 2)
    return out


def run_answers(rows: list[dict], workers: int) -> None:
    """Fill in answer fields for every row, `workers` questions at a time.

    Only the LLM calls run in threads; rows are updated here, in the main thread.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(answer_and_judge, r["question"], r["sources"]): r for r in rows}
        for done, future in enumerate(as_completed(futures), start=1):
            futures[future].update(future.result())
            if done % 10 == 0 or done == len(rows):
                print(f"  answered + judged {done}/{len(rows)}", flush=True)


# ---------- Summary ----------


def mean_of(rows: Sequence[dict], key: str) -> float | None:
    values = [r[key] for r in rows if r.get(key) is not None]
    return round(mean(values), 4) if values else None


def summarize_rows(rows: Sequence[dict], mode: str) -> dict:
    totals: dict = {"questions": len(rows), **summarize([r["scored"] for r in rows])}
    if mode == "full":
        ok = [r for r in rows if not r.get("error")]
        totals |= {
            "faithfulness": mean_of(ok, "faithfulness"),  # refusals have none: skipped
            "citation_accuracy": mean_of(ok, "citation_accuracy"),
            "relevance": mean_of(ok, "relevance"),
            "refusal_rate": round(mean(r["refused"] for r in ok), 4) if ok else None,
            "invalid_citation_rate": (
                round(mean(bool(r["invalid_citations"]) for r in ok), 4) if ok else None
            ),
            "errors": len(rows) - len(ok),
            "cost_usd": round(sum(r.get("cost_usd") or 0 for r in rows), 4),
            "avg_seconds": mean_of(ok, "seconds"),
        }  # fmt: skip
    return totals


def by_subreddit(rows: Sequence[dict], mode: str) -> dict[str, dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["subreddit"]].append(r)
    return {sub: summarize_rows(group, mode) for sub, group in sorted(groups.items())}


COLUMNS = {
    "retrieval": ["recall@1", "recall@5", "recall@10", "mrr", "in_context", "found"],
    "full": ["recall@10", "mrr", "in_context", "faithfulness", "citation_accuracy", "relevance",
             "refusal_rate", "invalid_citation_rate"],
}  # fmt: skip


def format_table(totals: dict, per_sub: dict[str, dict], mode: str) -> str:
    cols = COLUMNS[mode]
    names = {"citation_accuracy": "cite_acc", "refusal_rate": "refusals",
             "invalid_citation_rate": "bad_cites", "faithfulness": "faithful"}  # fmt: skip
    short = [names.get(c, c) for c in cols]
    lines = [f"{'':20s}" + "".join(f"{c:>13s}" for c in short)]
    for name, t in [("ALL", totals), *per_sub.items()]:
        cells = "".join(f"{t[c]:>13.3f}" if t.get(c) is not None else f"{'-':>13s}" for c in cols)
        lines.append(f"{name[:20]:20s}{cells}")
    return "\n".join(lines)


# ---------- Saving ----------

INSERT_RESULT = """
INSERT INTO eval_results (run_id, question_id, question, subreddit, expected_thread, rank,
    in_context, retrieved_threads, answer, refused, cited, invalid_citations, faithfulness,
    citation_accuracy, relevance, claims, cost_usd, seconds, error)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


def save_run(
    conn: psycopg.Connection, *, mode: str, label: str | None, config: dict, golden_file: str,
    rows: Sequence[dict], totals: dict,
) -> int:  # fmt: skip
    with conn.transaction():
        run_id = conn.execute(
            """INSERT INTO eval_runs (finished_at, mode, label, config, golden_file,
                   n_questions, totals, cost_usd)
               VALUES (now(), %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (mode, label, Jsonb(config), golden_file, len(rows), Jsonb(totals),
             totals.get("cost_usd")),
        ).fetchone()[0]  # fmt: skip
        conn.cursor().executemany(INSERT_RESULT, [
            (run_id, r["question_id"], r["question"], r["subreddit"], r["expected_thread"],
             r["rank"], r["in_context"], r["retrieved_threads"], r.get("answer"),
             r.get("refused"), r.get("cited"), r.get("invalid_citations"),
             r.get("faithfulness"), r.get("citation_accuracy"), r.get("relevance"),
             Jsonb(r["claims"]) if r.get("claims") is not None else None,
             r.get("cost_usd"), r.get("seconds"), r.get("error"))
            for r in rows
        ])  # fmt: skip
    return run_id


# ---------- Main ----------


def run(
    mode: str = "full", label: str | None = None, overrides: Sequence[str] = (),
    golden_file: Path = GOLDEN_FILE, limit: int | None = None, workers: int = 6,
) -> tuple[int, dict]:  # fmt: skip
    applied = apply_overrides(overrides)
    settings = get_settings()
    config = config_snapshot(settings) | {"overrides": applied}
    golden = load_golden(golden_file, limit)
    started = time.monotonic()
    print(f"eval: {len(golden)} questions, mode={mode}, label={label or '-'}, "
          f"overrides={applied or 'none'}", flush=True)  # fmt: skip

    with connect() as conn:
        rows = run_retrieval(conn, golden)
        print(f"  retrieval done ({time.monotonic() - started:.1f}s)", flush=True)
        if mode == "full":
            run_answers(rows, workers)
        totals = summarize_rows(rows, mode)
        per_sub = by_subreddit(rows, mode)
        totals["by_subreddit"] = per_sub
        totals["minutes"] = round((time.monotonic() - started) / 60, 2)
        run_id = save_run(conn, mode=mode, label=label, config=config,
                          golden_file=str(golden_file), rows=rows, totals=totals)  # fmt: skip

    print(f"\nrun #{run_id}  ({totals['minutes']} min"
          + (f", ${totals['cost_usd']:.2f}, {totals['errors']} errors" if mode == "full" else "")
          + ")")  # fmt: skip
    print(format_table(totals, per_sub, mode))
    return run_id, totals


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the golden set and score it.")
    parser.add_argument("--mode", choices=["full", "retrieval"], default="full")
    parser.add_argument("--label", help="short name for this run, e.g. baseline")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="NAME=VALUE", help="override a setting (repeatable)")  # fmt: skip
    parser.add_argument("--golden", type=Path, default=GOLDEN_FILE)
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--workers", type=int, default=6, help="questions answered at once")
    args = parser.parse_args()
    run(args.mode, args.label, args.overrides, args.golden, args.limit, args.workers)


if __name__ == "__main__":
    main()
