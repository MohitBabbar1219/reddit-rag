"""Tests for eval/runner.py: overrides, summary math, and a full run with fake
retrieval/LLM/judge saved to a throwaway database."""

import contextlib
import json
import os
import uuid
from datetime import UTC, datetime

import pytest

import reddit_rag.eval.runner as runner
from reddit_rag.answer import NOT_ENOUGH_INFO
from reddit_rag.config import get_settings
from reddit_rag.eval.judge import Faithfulness, Relevance
from reddit_rag.eval.metrics import QuestionResult
from reddit_rag.llm import Reply
from reddit_rag.search.fetch import Source
from reddit_rag.search.pipeline import Retrieval


@pytest.fixture(autouse=True)
def restore_settings():
    """apply_overrides changes os.environ: undo it after each test."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)
    get_settings.cache_clear()


# ---------- Overrides ----------


def test_overrides_change_settings():
    applied = runner.apply_overrides(["answer_model=cheap/model", " RRF_K = 40 "])
    assert applied == {"answer_model": "cheap/model", "rrf_k": "40"}
    assert (get_settings().answer_model, get_settings().rrf_k) == ("cheap/model", 40)


@pytest.mark.parametrize("bad", ["answer_model", "not_a_setting=1"])
def test_bad_override_names(bad):
    with pytest.raises(SystemExit):
        runner.apply_overrides([bad])


def test_bad_override_value_fails_before_the_run():
    with pytest.raises(ValueError):
        runner.apply_overrides(["rrf_k=lots"])


def test_config_snapshot_leaves_out_secrets():
    runner.apply_overrides(["openrouter_api_key=secret"])
    snapshot = runner.config_snapshot(get_settings())
    assert "openrouter_api_key" not in snapshot and "database_url" not in snapshot
    assert snapshot["rrf_k"] == get_settings().rrf_k


# ---------- Summary ----------


def row(qid, sub, rank, **answer):
    scored = QuestionResult(qid, "t", rank=rank, in_context=rank is not None and rank <= 3)
    return {"question_id": qid, "subreddit": sub, "scored": scored, **answer}


def test_summary_full_mode():
    rows = [
        row("q1", "a", 1, faithfulness=1.0, citation_accuracy=0.8, relevance=1.0,
            refused=False, invalid_citations=[], cost_usd=0.02, seconds=4.0, error=None),
        row("q2", "a", 2, faithfulness=0.5, citation_accuracy=0.5, relevance=0.5,
            refused=False, invalid_citations=[9], cost_usd=0.02, seconds=6.0, error=None),
        row("q3", "b", None, faithfulness=None, citation_accuracy=None, relevance=0.0,
            refused=True, invalid_citations=[], cost_usd=0.01, seconds=2.0, error=None),
        row("q4", "b", 5, error="RateLimitError: slow down", cost_usd=None, seconds=1.0),
    ]  # fmt: skip
    totals = runner.summarize_rows(rows, "full")
    assert totals["questions"] == 4
    assert totals["recall@10"] == 0.75  # retrieval counts every question, even failed ones
    assert totals["faithfulness"] == 0.75  # q1, q2 only: refusal has none, q4 failed
    assert totals["relevance"] == 0.5  # q1-q3
    assert totals["refusal_rate"] == round(1 / 3, 4)
    assert totals["invalid_citation_rate"] == round(1 / 3, 4)
    assert (totals["errors"], totals["cost_usd"], totals["avg_seconds"]) == (1, 0.05, 4.0)

    per_sub = runner.by_subreddit(rows, "full")
    assert per_sub["a"]["faithfulness"] == 0.75 and per_sub["b"]["refusal_rate"] == 1.0

    table = runner.format_table(totals, per_sub, "full")
    assert table.splitlines()[1].startswith("ALL") and "0.750" in table


def test_summary_retrieval_mode_has_no_answer_metrics():
    totals = runner.summarize_rows([row("q1", "a", 1)], "retrieval")
    assert totals["recall@1"] == 1.0 and "faithfulness" not in totals


# ---------- A whole run ----------


def source(thread):
    return Source(
        chunk_id=uuid.uuid4(), thread_id=thread, comment_id=None, chunk_type="post", part=0,
        text="t", subreddit="s", thread_title="T", flair=None, score=1,
        created_utc=datetime(2026, 10, 1, tzinfo=UTC), url="u",
    )  # fmt: skip


@pytest.fixture
def fake_pipeline(monkeypatch, migrated_db, tmp_path):
    golden = tmp_path / "golden.jsonl"
    golden.write_text("".join(json.dumps(g) + "\n" for g in [
        {"id": "q1", "question": "found?", "thread_id": "t1", "subreddit": "a"},
        {"id": "q2", "question": "refuse?", "thread_id": "t9", "subreddit": "b"},
        {"id": "q3", "question": "explode?", "thread_id": "t1", "subreddit": "b"},
    ]))  # fmt: skip

    def fake_retrieve(conn, question):
        return Retrieval(query=question, hits=[], candidates=2, thread_ranking=["t1", "t2"])

    monkeypatch.setattr(runner, "retrieve", fake_retrieve)
    monkeypatch.setattr(runner, "run_retrieval", _with_sources(runner.run_retrieval))

    def fake_answer(question, sources):
        if question == "explode?":
            raise RuntimeError("boom")
        text = NOT_ENOUGH_INFO if question == "refuse?" else "Yes [1]."
        return Reply(text, "m", 1, 1, 0.01, 0.1)

    monkeypatch.setattr(runner, "generate_answer", fake_answer)

    def fake_faithfulness(answer, sources):
        if answer == NOT_ENOUGH_INFO:
            return Faithfulness(None, None, [], 0.0)
        return Faithfulness(1.0, 1.0, [{"claim": "c", "verdict": "supported"}], 0.02)

    monkeypatch.setattr(runner, "judge_faithfulness", fake_faithfulness)
    monkeypatch.setattr(runner, "judge_relevance", lambda q, a: Relevance(
        0.0 if a == NOT_ENOUGH_INFO else 1.0, 1, "", 0.01))  # fmt: skip
    monkeypatch.setattr(runner, "connect", lambda: contextlib.nullcontext(migrated_db))
    return golden


def _with_sources(original):
    """Give each question one source from its top thread, as real retrieval would."""

    def wrapped(conn, golden):
        rows = original(conn, golden)
        for r in rows:
            r["sources"] = [source("t1")]
        return rows

    return wrapped


def test_full_run_is_saved(migrated_db, fake_pipeline, capsys):
    run_id, totals = runner.run(mode="full", label="test", golden_file=fake_pipeline, workers=2)

    assert totals["recall@1"] == round(2 / 3, 4)  # q1 and q3 expect t1, ranked #1
    assert (totals["errors"], totals["faithfulness"], totals["refusal_rate"]) == (1, 1.0, 0.5)
    assert "ALL" in capsys.readouterr().out

    saved = migrated_db.execute(
        "SELECT mode, label, n_questions, totals->>'faithfulness', config->'overrides'"
        " FROM eval_runs WHERE id = %s", (run_id,)
    ).fetchone()  # fmt: skip
    assert saved == ("full", "test", 3, "1.0", {})
    results = {
        r[0]: r[1:]
        for r in migrated_db.execute(
            "SELECT question_id, rank, refused, faithfulness, error, retrieved_threads"
            " FROM eval_results WHERE run_id = %s", (run_id,)
        )
    }  # fmt: skip
    assert results["q1"] == (1, False, 1.0, None, ["t1", "t2"])
    assert results["q2"] == (None, True, None, None, ["t1", "t2"])  # t9 never found
    assert results["q3"][3] == "RuntimeError: boom"  # failed, but the run went on


def test_retrieval_only_run_makes_no_llm_calls(migrated_db, fake_pipeline, monkeypatch):
    monkeypatch.setattr(runner, "generate_answer", lambda *a: pytest.fail("LLM called"))
    run_id, totals = runner.run(mode="retrieval", golden_file=fake_pipeline, limit=2)
    assert totals["questions"] == 2 and "cost_usd" not in totals
    answers = migrated_db.execute(
        "SELECT count(answer) FROM eval_results WHERE run_id = %s", (run_id,)
    ).fetchone()[0]
    assert answers == 0


def test_answer_is_kept_when_judging_fails(monkeypatch):
    monkeypatch.setattr(
        runner, "generate_answer", lambda q, s: Reply("Yes [1].", "m", 1, 1, 0.01, 0)
    )

    def broken_judge(answer, sources):
        raise runner.llm.LLMError("judge returned no usable claims")

    monkeypatch.setattr(runner, "judge_faithfulness", broken_judge)
    out = runner.answer_and_judge("q?", [source("t1")])
    assert out["answer"] == "Yes [1]." and out["cited"] == [1] and out["cost_usd"] == 0.01
    assert out["error"].startswith("LLMError") and "faithfulness" not in out
