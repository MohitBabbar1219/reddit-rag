import uuid
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from reddit_rag.config import Settings
from reddit_rag.ingest.chunk import (
    Sizes,
    chunk_id,
    comment_chunks,
    post_chunks,
    search_text,
    snippet,
    split_text,
    thread_chunks,
)

SIZES = Sizes(context_chars=200, max_chars=2000)


def post_chunk(t):
    (chunk,) = post_chunks(t, SIZES)  # exactly one part
    return chunk


def comment_chunk(t, c, parent, context_chars):
    chunks = comment_chunks(t, c, parent, Sizes(context_chars, 2000))
    assert len(chunks) <= 1
    return chunks[0] if chunks else None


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
    assert post_chunks(thread(title="", body=body), SIZES) == []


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
    chunks = thread_chunks(thread(), comments, SIZES)
    assert [(c.chunk_type, c.comment_id) for c in chunks] == [
        ("post", None), ("comment", "a"), ("comment", "b"), ("comment", "c"),
    ]  # fmt: skip
    assert "Replying to: Write a runbook." in chunks[2].text
    assert "Replying to" not in chunks[3].text  # unknown parent: no line, no crash


def test_thread_chunks_without_post_text():
    chunks = thread_chunks(thread(title="", body=""), [comment("a")], SIZES)
    assert [c.chunk_type for c in chunks] == ["comment"]


# ---------- Sizes come from config ----------


def test_sizes_from_settings():
    assert Sizes.from_settings(Settings(_env_file=None)) == SIZES


# ---------- split_text (5.3) ----------


def test_short_text_is_one_part():
    assert split_text("short", 100) == ["short"]


def test_splits_between_paragraphs_and_packs_small_ones_together():
    a, b, c = "a" * 40, "b" * 40, "c" * 40
    assert split_text(f"{a}\n\n{b}\n\n{c}", 90) == [f"{a}\n\n{b}", c]


def test_heading_stays_with_the_paragraph_after_it():
    intro, heading, section = "i" * 50, "# Job market today", "s" * 50
    parts = split_text(f"{intro}\n\n{heading}\n\n{section}", 90)
    assert parts == [intro, f"{heading}\n\n{section}"]


def test_heading_at_the_end_is_kept():
    assert split_text("a" * 60 + "\n\n# Trailing heading", 60) == ["a" * 60, "# Trailing heading"]


def test_long_paragraph_splits_between_sentences():
    s1, s2, s3 = "One " * 9 + "end.", "Two " * 9 + "end.", "Three " * 6 + "end."
    parts = split_text(f"{s1} {s2} {s3}", 90)
    assert parts == [f"{s1} {s2}", s3]


def test_giant_sentence_splits_between_words():
    parts = split_text("word " * 100, 50)
    assert all(len(p) <= 50 for p in parts)
    assert " ".join(parts).split() == ["word"] * 100  # nothing lost


def test_giant_word_is_cut():
    parts = split_text("x" * 120, 50)
    assert parts == ["x" * 50, "x" * 50, "x" * 20]


def test_split_never_exceeds_limit_and_keeps_all_words():
    text = "\n\n".join(f"Paragraph {i}. " + "Some sentence here. " * (i * 7) for i in range(1, 9))
    parts = split_text(text, 300)
    assert all(len(p) <= 300 for p in parts)
    assert " ".join(parts).split() == text.split()


# ---------- Long posts and comments become parts ----------

LONG_BODY = "\n\n".join(f"Paragraph {i}: " + "we rotate on-call weekly. " * 20 for i in range(6))


def test_long_post_parts_each_repeat_the_title():
    chunks = post_chunks(thread(body=LONG_BODY), Sizes(context_chars=200, max_chars=1000))
    assert len(chunks) > 1
    assert [c.part for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        assert c.text.startswith("How do you handle on-call?\n\n")
        assert len(c.text) <= 1000
        assert c.chunk_type == "post"


def test_long_comment_parts_each_repeat_the_header():
    parent = comment(id="c0", body="We rotate weekly.")
    chunks = comment_chunks(
        thread(), comment(body=LONG_BODY, parent="c0"), parent, Sizes(200, max_chars=1000)
    )
    assert len(chunks) > 1
    for c in chunks:
        assert c.text.startswith(
            "Thread: How do you handle on-call?\nReplying to: We rotate weekly.\n\n"
        )
        assert len(c.text) <= 1000
        assert c.comment_id == "c1"


def test_title_only_post_is_not_given_an_empty_header():
    (chunk,) = post_chunks(thread(body=""), SIZES)
    assert chunk.text == "How do you handle on-call?"


# ---------- IDs (5.4) ----------


def test_chunk_id_is_stable_across_runs():
    # A fixed value: if this ever changes, every chunk in Postgres and Qdrant gets a new ID
    assert chunk_id("p1", "c1", 0) == uuid.UUID("1ca20930-521c-57ad-9408-00c1dc048e97")


def test_chunk_id_differs_by_thread_comment_and_part():
    ids = {
        chunk_id("p1", None, 0),  # post
        chunk_id("p1", None, 1),  # post, second part
        chunk_id("p1", "c1", 0),  # comment
        chunk_id("p1", "c1", 1),
        chunk_id("p1", "c2", 0),
        chunk_id("p2", None, 0),
    }
    assert len(ids) == 6


def test_chunk_id_does_not_depend_on_text():
    chunk = post_chunk(thread())
    edited = replace(chunk, text="completely different text")
    assert chunk.id == edited.id


def test_chunk_has_its_id():
    chunk = post_chunk(thread())
    assert chunk.id == chunk_id("p1", None, 0)
    assert chunk.id.version == 5
