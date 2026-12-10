"""Tests for search/rerank.py: the wrapper with a fake model, plus the real model if cached."""

from pathlib import Path

import pytest

from reddit_rag.search.rerank import Reranker


class FakeCrossEncoder:
    """Score = how many of the query's words appear in the text."""

    def __init__(self, drop_one=False):
        self.drop_one = drop_one

    def rerank(self, query, documents, batch_size=64):
        words = set(query.lower().split())
        scores = [len(words & set(d.lower().split())) for d in documents]
        return scores[:-1] if self.drop_one else scores


def test_scores_come_back_in_input_order_as_floats():
    scores = Reranker(FakeCrossEncoder()).scores("notice period", ["laptop", "notice period"])
    assert scores == [0.0, 2.0] and all(isinstance(s, float) for s in scores)


def test_no_texts_no_model_call():
    assert Reranker(None).scores("q", []) == []


def test_wrong_number_of_scores_is_an_error():
    with pytest.raises(ValueError):
        Reranker(FakeCrossEncoder(drop_one=True)).scores("q", ["a", "b"])


MODEL_CACHE = Path("models/models--Xenova--ms-marco-MiniLM-L-6-v2")


@pytest.mark.skipif(not MODEL_CACHE.exists(), reason="reranker not downloaded yet")
def test_real_model_prefers_the_relevant_text():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    reranker = Reranker(TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2", cache_dir="models"))
    relevant, other = reranker.scores(
        "can I buy out my notice period?",
        ["Yes, most companies let you pay the buyout amount and leave early.",
         "We rotate on-call weekly and write a handover doc."],
    )  # fmt: skip
    assert relevant > other


class FakeRerankAPI:
    """Stands in for the OpenAI client's post(): scores = text length, best first."""

    def __init__(self, skip_last=False):
        self.skip_last, self.calls = skip_last, []

    def post(self, path, cast_to, body):
        self.calls.append((path, body))
        docs = body["documents"]
        results = [{"index": i, "relevance_score": float(len(d))} for i, d in enumerate(docs)]
        results.sort(key=lambda r: r["relevance_score"], reverse=True)
        if self.skip_last:
            results = results[:-1]
        return {"results": results, "usage": {"cost": 0.0001}}


def test_api_reranker_puts_scores_back_in_input_order():
    from reddit_rag.search.rerank import OpenRouterRerankModel

    api = FakeRerankAPI()
    model = OpenRouterRerankModel(api, "cohere/rerank-5-pro")
    assert Reranker(model).scores("q", ["bb", "a", "ccc"]) == [2.0, 1.0, 3.0]
    ((path, body),) = api.calls
    assert path == "/rerank" and body["model"] == "cohere/rerank-5-pro" and body["query"] == "q"
    assert model.cost_usd == 0.0001


def test_api_reranker_missing_score_is_an_error():
    from reddit_rag.search.rerank import OpenRouterRerankModel

    with pytest.raises(ValueError):
        Reranker(OpenRouterRerankModel(FakeRerankAPI(skip_last=True), "m")).scores("q", ["a", "b"])
