from datetime import UTC, datetime

import pytest

from reddit_rag.ingest.chunk import (
    comment_chunk,
    post_chunk,
    search_text,
    snippet,
    thread_chunks,
)

WHEN = datetime(2026, 10, 5, tzinfo=UTC)


def thread(title="How do you handle on-call?", body="We rotate weekly. Is that normal?"):
    return {
        "id": "p1", "subreddit": "experienceddevs", "title": title, "body": body,
        "created_utc": WHEN,
    }  # fmt: skip


# ---------- search_text ----------


def test_search_text_removes_zero_width_filler():
    assert search_text("line one\n\n&#x200B;\n\nline two") == "line one\n\nline two"


def test_search_text_replaces_image_urls():
    url = "https://preview.redd.it/6g9b.png?width=986&format=png&auto=webp&s=67c6"
    assert search_text(f"See my screen: {url} thoughts?") == "See my screen: [image] thoughts?"


def test_search_text_collapses_blank_lines_and_trims():
    assert search_text("\n a\n\n\n\n\nb \n") == "a\n\nb"


def test_search_text_leaves_normal_links_alone():
    assert search_text("docs at https://example.com/x") == "docs at https://example.com/x"


# ---------- post_chunk ----------


def test_post_chunk_is_title_then_body():
    chunk = post_chunk(thread())
    assert chunk.text == "How do you handle on-call?\n\nWe rotate weekly. Is that normal?"
    assert chunk.chunk_type == "post"
    assert chunk.comment_id is None
    assert chunk.part == 0
    assert (chunk.thread_id, chunk.subreddit, chunk.created_utc) == ("p1", "experienceddevs", WHEN)


def test_title_only_post():
    assert post_chunk(thread(body="")).text == "How do you handle on-call?"


def test_body_only_post_when_mods_removed_the_title():
    assert post_chunk(thread(title="")).text == "We rotate weekly. Is that normal?"


@pytest.mark.parametrize("body", ["", "&#x200B;", "\n\n"])
def test_no_chunk_when_nothing_is_left(body):
    assert post_chunk(thread(title="", body=body)) is None


# ---------- snippet ----------


def test_snippet_short_text_unchanged_but_one_line():
    assert snippet("We rotate\n\nweekly.", 200) == "We rotate weekly."


def test_snippet_cuts_at_word_boundary():
    assert snippet("one two three four", 12) == "one two…"


def test_snippet_drops_trailing_punctuation_before_ellipsis():
    assert snippet("First part, second part", 12) == "First part…"


def test_snippet_hard_cuts_one_giant_word():
    assert snippet("x" * 50, 10) == "x" * 10 + "…"


# ---------- comment chunks ----------

CTX = 200


def comment(id="c1", body="Write a runbook.", parent=None):
    return {
        "id": id, "body": body, "parent_comment_id": parent,
        "created_utc": datetime(2026, 10, 6, tzinfo=UTC),
    }  # fmt: skip


def test_top_level_comment_has_thread_line_only():
    chunk = comment_chunk(thread(), comment(), parent=None, context_chars=CTX)
    assert chunk.text == "Thread: How do you handle on-call?\n\nWrite a runbook."
    assert (chunk.chunk_type, chunk.comment_id, chunk.thread_id) == ("comment", "c1", "p1")
    assert chunk.created_utc == datetime(2026, 10, 6, tzinfo=UTC)  # the comment's time


def test_reply_has_thread_and_parent_lines():
    parent = comment(id="c0", body="We rotate weekly,\nbut handover is messy.")
    chunk = comment_chunk(thread(), comment(parent="c0"), parent, context_chars=CTX)
    assert chunk.text == (
        "Thread: How do you handle on-call?\n"
        "Replying to: We rotate weekly, but handover is messy.\n\n"
        "Write a runbook."
    )


def test_removed_title_falls_back_to_body_opening():
    t = thread(title="", body="So last week I was tinkering with our interview round. " * 10)
    chunk = comment_chunk(t, comment(), None, context_chars=60)
    first_line = chunk.text.split("\n")[0]
    assert first_line.startswith("Thread: So last week I was tinkering")
    assert first_line.endswith("…")
    assert len(first_line) <= len("Thread: ") + 61


def test_no_thread_line_when_title_and_body_are_gone():
    chunk = comment_chunk(thread(title="", body=""), comment(), None, context_chars=CTX)
    assert chunk.text == "Write a runbook."


def test_reply_without_thread_text_still_gets_parent_line():
    parent = comment(id="c0", body="We rotate weekly.")
    t = thread(title="", body="")
    chunk = comment_chunk(t, comment(parent="c0"), parent, context_chars=CTX)
    assert chunk.text == "Replying to: We rotate weekly.\n\nWrite a runbook."


def test_comment_with_no_text_left_gives_no_chunk():
    assert comment_chunk(thread(), comment(body="&#x200B;"), None, context_chars=CTX) is None


def test_thread_chunks_post_first_then_each_comment():
    comments = [comment("a"), comment("b", parent="a"), comment("c", parent="missing")]
    chunks = thread_chunks(thread(), comments, context_chars=CTX)
    assert [(c.chunk_type, c.comment_id) for c in chunks] == [
        ("post", None), ("comment", "a"), ("comment", "b"), ("comment", "c"),
    ]  # fmt: skip
    assert "Replying to: Write a runbook." in chunks[2].text
    assert "Replying to" not in chunks[3].text  # unknown parent: no line, no crash


def test_thread_chunks_without_post_text():
    chunks = thread_chunks(thread(title="", body=""), [comment("a")], context_chars=CTX)
    assert [c.chunk_type for c in chunks] == ["comment"]
