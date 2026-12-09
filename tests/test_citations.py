"""Tests for citations.py: parsing [n] markers and mapping them to sources."""

import uuid
from datetime import UTC, datetime

import pytest

from reddit_rag.citations import marker_numbers, resolve_citations
from reddit_rag.search.fetch import Source


def sources(n):
    return [
        Source(
            chunk_id=uuid.uuid4(), thread_id=f"p{i}", comment_id=None, chunk_type="post", part=0,
            text="t", subreddit="developersindia", thread_title=f"Thread {i}", flair=None,
            score=1, created_utc=datetime(2026, 10, 1, tzinfo=UTC),
            url=f"https://www.reddit.com/r/developersIndia/comments/p{i}/",
        )
        for i in range(1, n + 1)
    ]  # fmt: skip


@pytest.mark.parametrize(
    "marker, numbers",
    [("[3]", [3]), ("[1, 4]", [1, 4]), ("[1,4]", [1, 4]), ("[1-3]", [1, 2, 3]),
     ("[2–4]", [2, 3, 4]), ("[ 1 , 3-4 ]", [1, 3, 4]), ("[5-2]", [5, 2]), ("[1-500]", [1, 500])],
)  # fmt: skip
def test_marker_numbers(marker, numbers):
    assert marker_numbers(marker) == numbers


def test_maps_numbers_to_links_in_order_of_first_mention():
    result = resolve_citations("A [3]. B [1][3]. C [2].", sources(3))
    assert [c.number for c in result.citations] == [3, 1, 2]
    assert result.citations[0].url.endswith("/comments/p3/")
    assert result.citations[0].thread_title == "Thread 3"
    assert result.invalid == []
    assert result.text == "A [3]. B [1][3]. C [2]."


def test_normalises_lists_and_ranges():
    result = resolve_citations("A [1, 2]. B [2-4].", sources(4))
    assert result.text == "A [1][2]. B [2][3][4]."
    assert [c.number for c in result.citations] == [1, 2, 3, 4]


def test_drops_invalid_numbers_and_tidies_the_gap():
    result = resolve_citations("A [12]. B [0], C [2, 9] and D [3] .", sources(3))
    assert result.text == "A. B, C [2] and D [3]."
    assert result.invalid == [0, 9, 12]
    assert [c.number for c in result.citations] == [2, 3]


def test_duplicates_inside_one_marker():
    assert resolve_citations("A [2, 2].", sources(2)).text == "A [2]."


def test_leaves_other_brackets_and_indentation_alone():
    text = "See [image] and [this](https://x.y).\n  - nested bullet [1]"
    assert resolve_citations(text, sources(1)).text == text


def test_no_sources_means_every_number_is_invalid():
    result = resolve_citations("Claim [1].", [])
    assert (result.text, result.citations, result.invalid) == ("Claim.", [], [1])


def test_no_markers():
    result = resolve_citations("No citations here.", sources(2))
    assert (result.citations, result.invalid) == ([], [])
