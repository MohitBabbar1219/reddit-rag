"""Tests for search/semantic.py, on a throwaway Qdrant collection with hand-made vectors.

The fake embedder maps each text to a fixed 3-d direction, so we know exactly
which points are "closest" to a query.
"""

import uuid
from datetime import UTC, datetime

import numpy as np
import pytest
from qdrant_client.models import PointStruct

from reddit_rag.db.qdrant import ensure_collection
from reddit_rag.embedding import Embedder
from reddit_rag.search.filters import NO_FILTERS, Filters
from reddit_rag.search.semantic import semantic_search

SEPT = int(datetime(2026, 9, 15, tzinfo=UTC).timestamp())
OCT = int(datetime(2026, 10, 15, tzinfo=UTC).timestamp())

DIRECTIONS = {
    "notice period": [1.0, 0.0, 0.0],
    "laptop": [0.0, 1.0, 0.0],
}


class FakeModel:
    def embed(self, texts, batch_size=32):
        for text in texts:
            assert text.startswith("Q: "), "queries must get the model's query prefix"
            yield np.array(DIRECTIONS[text.removeprefix("Q: ")])


# (vector, subreddit, flair, created_utc)
POINTS = {
    "exact": ([1.0, 0.0, 0.0], "developersindia", "Career", SEPT),
    "close": ([0.9, 0.3, 0.0], "cscareerquestions", None, OCT),
    "far": ([0.0, 1.0, 0.0], "developersindia", "Help", OCT),
}
IDS = {name: uuid.uuid5(uuid.NAMESPACE_URL, name) for name in POINTS}


@pytest.fixture
def search(qdrant, collection_name):
    ensure_collection(qdrant, collection_name, dim=3)
    qdrant.upsert(
        collection_name,
        points=[
            PointStruct(
                id=str(IDS[name]),
                vector=vector,
                payload={"subreddit": sub, "flair": flair, "created_utc": when},
            )
            for name, (vector, sub, flair, when) in POINTS.items()
        ],
        wait=True,
    )
    embedder = Embedder(FakeModel(), dim=3, query_prefix="Q: ")

    def run(query, filters=NO_FILTERS, k=50):
        results = semantic_search(
            query, filters, k, client=qdrant, embedder=embedder, collection=collection_name
        )
        names = {v: n for n, v in IDS.items()}
        return [names[i] for i, _ in results], [s for _, s in results]

    return run


def test_closest_meaning_first(search):
    names, scores = search("notice period")
    assert names == ["exact", "close", "far"]
    assert scores[0] == pytest.approx(1.0)  # identical direction: cosine 1
    assert scores == sorted(scores, reverse=True)


def test_a_different_query_finds_different_chunks(search):
    assert search("laptop")[0][0] == "far"


def test_subreddit_filter_ignores_case(search):
    assert search("notice period", Filters(subreddits=("CSCareerQuestions",)))[0] == ["close"]


def test_flair_filter(search):
    assert search("notice period", Filters(flairs=("Career", "Help")))[0] == ["exact", "far"]


def test_date_filter(search):
    october = Filters(
        after=datetime(2026, 10, 1, tzinfo=UTC), before=datetime(2026, 11, 1, tzinfo=UTC)
    )
    assert search("notice period", october)[0] == ["close", "far"]


def test_filter_applies_before_the_limit(search):
    # Top-1 overall is "exact", but with the filter we still get one result
    only_october = Filters(after=datetime(2026, 10, 1, tzinfo=UTC))
    assert search("notice period", only_october, k=1)[0] == ["close"]


@pytest.mark.parametrize("query", ["", "  "])
def test_empty_query(search, query):
    assert search(query) == ([], [])
