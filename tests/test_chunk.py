from datetime import UTC, datetime

import pytest

from reddit_rag.ingest.chunk import post_chunk, search_text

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
