"""Tests for eval/judge.py with a fake judge LLM: scoring math, refusals, bad replies."""

import json
import uuid
from datetime import UTC, datetime

import pytest

import reddit_rag.eval.judge as judge
from reddit_rag.answer import NOT_ENOUGH_INFO
from reddit_rag.llm import LLMError, Reply
from reddit_rag.search.fetch import Source

SOURCES = [
    Source(
        chunk_id=uuid.uuid4(), thread_id="p1", comment_id="c1", chunk_type="comment", part=0,
        text="Buyouts cost one month's pay.", subreddit="developersindia", thread_title="T",
        flair=None, score=5, created_utc=datetime(2026, 10, 1, tzinfo=UTC), url="u",
    )
]  # fmt: skip


@pytest.fixture
def fake_judge(monkeypatch):
    """Set state["reply"] to what the judge says; state["calls"] records prompts."""
    state = {"reply": "{}", "calls": []}

    def fake_chat(messages, model, **kwargs):
        state["calls"].append({"messages": messages, "model": model, **kwargs})
        return Reply(state["reply"], model, 100, 50, 0.002, 0.5)

    monkeypatch.setattr(judge, "chat", fake_chat)
    return state


def claims(*verdicts):
    return json.dumps({"claims": [
        {"claim": f"c{i}", "cited": [1], "verdict": v, "why": ""} for i, v in enumerate(verdicts)
    ]})  # fmt: skip


def test_faithfulness_scores(fake_judge):
    fake_judge["reply"] = claims("supported", "supported", "supported_elsewhere", "unsupported")
    result = judge.judge_faithfulness("Answer [1].", SOURCES, model="judge")
    assert result.score == 0.75  # 3 of 4 backed by some source
    assert result.citation_accuracy == 0.5  # 2 of 4 backed by the source they cite
    assert len(result.claims) == 4 and result.cost_usd == 0.002


def test_faithfulness_prompt_has_sources_and_answer(fake_judge):
    fake_judge["reply"] = claims("supported")
    judge.judge_faithfulness("Answer [1].", SOURCES, model="judge")
    call = fake_judge["calls"][0]
    user = call["messages"][1]["content"]
    assert "[1] r/developersindia | comment" in user and "Buyouts cost one month's pay." in user
    assert user.endswith("Answer:\nAnswer [1].")
    assert call["model"] == "judge"
    assert call["json_schema"] is judge.CLAIMS_SCHEMA


def test_refusal_is_not_judged(fake_judge):
    result = judge.judge_faithfulness(NOT_ENOUGH_INFO, SOURCES)
    assert (result.score, result.claims, fake_judge["calls"]) == (None, [], [])


def test_unknown_verdicts_are_ignored(fake_judge):
    fake_judge["reply"] = claims("supported", "maybe?")
    assert judge.judge_faithfulness("A [1].", SOURCES).score == 1.0


@pytest.mark.parametrize("reply", ['{"claims": []}', claims("maybe?"), "no json here"])
def test_judge_failures_raise(fake_judge, reply):
    fake_judge["reply"] = reply
    with pytest.raises(LLMError):
        judge.judge_faithfulness("A [1].", SOURCES)


@pytest.mark.parametrize("raw, score", [(5, 1.0), (4, 0.75), (3, 0.5), (1, 0.0)])
def test_relevance_maps_1_to_5_onto_0_to_1(fake_judge, raw, score):
    fake_judge["reply"] = json.dumps({"score": raw, "why": "ok"})
    result = judge.judge_relevance("q?", "a")
    assert (result.score, result.raw, result.why) == (score, raw, "ok")


def test_relevance_judge_does_not_see_sources(fake_judge):
    fake_judge["reply"] = '{"score": 5, "why": ""}'
    judge.judge_relevance("Can I buy out my notice?", "Yes [1].")
    assert fake_judge["calls"][0]["messages"][1]["content"] == (
        "Question: Can I buy out my notice?\n\nAnswer:\nYes [1]."
    )


@pytest.mark.parametrize("raw", [0, 6, "5", None])
def test_invalid_relevance_score_raises(fake_judge, raw):
    fake_judge["reply"] = json.dumps({"score": raw})
    with pytest.raises(LLMError):
        judge.judge_relevance("q?", "a")
