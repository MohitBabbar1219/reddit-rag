"""Tests for search/hyde.py (no real LLM calls)."""

from reddit_rag.llm import Reply
from reddit_rag.search import hyde


def test_asks_the_fast_model_with_the_question(monkeypatch):
    calls = []

    def fake_chat(messages, model, **kwargs):
        calls.append((messages, model, kwargs))
        return Reply("I moved at 3 YOE...", model, 10, 20, 0.0001, 1.0)

    monkeypatch.setattr(hyde, "chat", fake_chat)
    reply = hyde.hypothetical_answer("  Is switching to product worth it?  ")

    ((messages, model, kwargs),) = calls
    assert model == hyde.get_settings().fast_model
    assert messages[0]["content"].endswith("Question: Is switching to product worth it?")
    assert kwargs["temperature"] == 0.0 and kwargs["max_tokens"] >= 200
    assert reply.text == "I moved at 3 YOE..."


def test_model_can_be_overridden(monkeypatch):
    monkeypatch.setattr(hyde, "chat", lambda m, model, **k: Reply("x", model, 1, 1, 0, 0))
    assert hyde.hypothetical_answer("q?", model="other/model").model == "other/model"
