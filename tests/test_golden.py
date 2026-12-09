"""Tests for eval/golden.py: thread selection and parsing the drafter's reply."""

from datetime import UTC, datetime

import pytest

import reddit_rag.eval.golden as golden
from reddit_rag.ingest.load import save_threads
from reddit_rag.ingest.threads import Thread
from reddit_rag.llm import LLMError, Reply, parse_json

T0 = int(datetime(2026, 10, 1, tzinfo=UTC).timestamp())


def thread(id, title="Should I switch jobs?", flair="Career", score=20, n_comments=5, body=""):
    post = {
        "id": id, "subreddit": "developersIndia", "title": title, "selftext": body,
        "link_flair_text": flair, "score": score, "num_comments": n_comments, "created_utc": T0,
    }  # fmt: skip
    comments = [
        {"id": f"{id}_{i}", "subreddit": "developersIndia", "link_id": f"t3_{id}",
         "parent_comment_id": None, "body": f"answer {i}", "score": 10 - i, "created_utc": T0}
        for i in range(n_comments)
    ]  # fmt: skip
    return Thread(post=post, comments=comments)


def test_candidates_filter(migrated_db):
    save_threads(migrated_db, "developersIndia", [
        thread("good"),
        thread("few_comments", n_comments=4),
        thread("low_score", score=9),
        thread("mega", title="Weekly Discussion Thread"),
        thread("hiring", flair="Hiring"),
        # cleaning (ingest/clean.py) has already blanked removed titles by this point
        thread("no_title_no_body", title=""),
        thread("no_title_long_body", title="", body="x" * 201),
    ])  # fmt: skip
    ids = {r["id"] for r in golden.candidates(migrated_db)}
    assert ids == {"good", "no_title_long_body"}


def test_allocate_uses_sqrt_and_sums_to_n():
    shares = golden.allocate({"General": 400, "Career": 100, "Tips": 4}, 25)
    assert sum(shares.values()) == 25
    # sqrt weights 20 : 10 : 2 -> 15.6 : 7.8 : 1.6 -> rounds to 16 + 8 + 2 = 26,
    # one too many, taken back from the biggest flair
    assert shares == {"General": 15, "Career": 8, "Tips": 2}


def test_allocate_never_takes_more_than_a_flair_has():
    shares = golden.allocate({"big": 100, "tiny": 1}, 50)
    assert shares["tiny"] <= 1 and sum(shares.values()) == 50


def test_pick_threads_is_repeatable_and_respects_counts():
    rows = [{"id": f"{s}{i}", "subreddit": s, "flair": f"f{i % 3}"}
            for s in ("a", "b") for i in range(30)]  # fmt: skip
    first = golden.pick_threads(rows, {"a": 10, "b": 5}, seed=1)
    assert first == golden.pick_threads(rows, {"a": 10, "b": 5}, seed=1)
    assert first != golden.pick_threads(rows, {"a": 10, "b": 5}, seed=2)
    assert sum(r["subreddit"] == "a" for r in first) == 10
    assert sum(r["subreddit"] == "b" for r in first) == 5
    assert len({r["id"] for r in first}) == 15  # no thread twice


@pytest.mark.parametrize(
    "text",
    ['{"question": "q?", "usable": true}',
     'Sure!\n```json\n{"question": "q?", "usable": true}\n```'],
)  # fmt: skip
def test_parse_json(text):
    assert parse_json(text)["question"] == "q?"


def test_parse_json_without_json():
    with pytest.raises(LLMError):
        parse_json("I can't do that")


def test_draft_question(migrated_db, monkeypatch):
    save_threads(migrated_db, "developersIndia", [thread("t1", body="My situation...")])
    seen = []

    def fake_chat(messages, model, **kwargs):
        seen.append(messages[1]["content"])
        return Reply('{"question": " How do I decide? ", "usable": true, "reason": "ok"}',
                     model, 1, 1, 0.001, 0.1)  # fmt: skip

    monkeypatch.setattr(golden, "chat", fake_chat)
    [row] = golden.candidates(migrated_db)
    draft = golden.draft_question(migrated_db, row, "m")
    assert draft["question"] == "How do I decide?"
    assert (draft["thread_id"], draft["usable"], draft["cost_usd"]) == ("t1", True, 0.001)
    digest = seen[0]
    assert "Title: Should I switch jobs?" in digest and "My situation..." in digest
    assert digest.index("(10 points) answer 0") < digest.index("(9 points) answer 1")


def drafts():
    return [
        {"thread_id": t, "subreddit": "developersindia", "flair": None, "title": "",
         "question": f"question {t}?", "usable": t != "bad", "reason": "", "cost_usd": 0}
        for t in ("a", "b", "bad", "c")
    ]  # fmt: skip


def test_apply_review_drops_edits_and_numbers():
    review = {"drop": {"b": "too generic"}, "edit": {"c": "better question?"}}
    kept = golden.apply_review(drafts(), review)
    assert [(g["id"], g["thread_id"], g["question"], g["edited"]) for g in kept] == [
        ("q001", "a", "question a?", False),
        ("q002", "c", "better question?", True),
    ]  # "bad" was marked unusable by the drafter


@pytest.mark.parametrize(
    "review", [{"drop": {"zzz": "typo"}}, {"drop": {"a": "x"}, "edit": {"a": "y?"}}]
)
def test_apply_review_rejects_mistakes(review):
    with pytest.raises(ValueError):
        golden.apply_review(drafts(), review)


@pytest.mark.parametrize(
    "body, expected",
    [("\n\n  Handling offshore teams in AI age\nI'm given...", "Handling offshore teams in AI age"),
     ("word " * 40, ("word " * 24).strip() + "…"), ("", "")],
)  # fmt: skip
def test_opening(body, expected):
    assert golden.opening(body) == expected
