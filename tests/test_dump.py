import json

from reddit_rag.ingest.download import FIELDS, month_bounds
from reddit_rag.ingest.dump import select

SEPT_START, SEPT_END = month_bounds("2026-09")


def line(**fields):
    base = {
        "id": "c1", "subreddit": "cscareerquestions", "author": "u", "body": "hi",
        "link_id": "t3_p", "parent_id": "t3_p", "score": 3, "created_utc": SEPT_START + 10,
        "distinguished": None, "controversiality": 0, "gilded": 0,  # extra dump fields
    }  # fmt: skip
    return json.dumps({**base, **fields}) + "\n"


def run(lines):
    stats = {"read": 0, "other_subreddit": 0, "other_month": 0, "kept": 0}
    return list(select(lines, "cscareerquestions", "comments", "2026-09", stats)), stats


def test_keeps_only_our_fields():
    items, _ = run([line()])
    assert list(items[0]) == FIELDS["comments"]


def test_rejects_other_subreddit_that_grep_let_through():
    items, stats = run([line(subreddit="cscareerquestionsIN"), line(subreddit="csMajors")])
    assert items == []
    assert stats["other_subreddit"] == 2


def test_subreddit_match_ignores_case():
    items, _ = run([line(subreddit="CSCareerQuestions")])
    assert len(items) == 1


def test_rejects_items_outside_the_month():
    items, stats = run([line(created_utc=SEPT_END), line(created_utc=SEPT_START - 1)])
    assert items == []
    assert stats["other_month"] == 2


def test_created_utc_as_string_is_fine():
    items, _ = run([line(created_utc=str(SEPT_START))])
    assert len(items) == 1


def test_blank_lines_are_skipped():
    items, stats = run(["\n", line()])
    assert len(items) == 1
    assert stats["read"] == 1
