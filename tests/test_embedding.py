from pathlib import Path

import numpy as np
import pytest

from reddit_rag.config import Settings
from reddit_rag.embedding import BGE_QUERY_PREFIX, QUERY_PREFIXES, Embedder


class FakeModel:
    """Vector = [length of text, 1.0, 0.0]. Records the order texts arrive in."""

    def __init__(self, dim=3):
        self.dim = dim
        self.received: list[str] = []

    def embed(self, texts, batch_size=32):
        for text in texts:
            self.received.append(text)
            yield np.array([len(text), 1.0, 0.0][: self.dim] + [0.0] * (self.dim - 3))


def test_vectors_come_back_in_input_order():
    texts = ["medium!", "a", "the longest text"]
    vectors = Embedder(FakeModel(), dim=3).embed_documents(texts)
    assert vectors.shape == (3, 3)
    assert [v[0] for v in vectors] == [7, 1, 16]  # matches each input's own length


def test_texts_are_embedded_shortest_first():
    model = FakeModel()
    Embedder(model, dim=3).embed_documents(["ccc", "a", "bb"])
    assert model.received == ["a", "bb", "ccc"]


def test_empty_input():
    vectors = Embedder(FakeModel(), dim=3).embed_documents([])
    assert vectors.shape == (0, 3)


def test_wrong_dim_is_a_clear_error():
    with pytest.raises(ValueError, match="EMBED_DIM"):
        Embedder(FakeModel(dim=3), dim=384).embed_documents(["hi"])


def test_query_gets_prefix_documents_dont():
    model = FakeModel()
    embedder = Embedder(model, dim=3, query_prefix="Q: ")
    embedder.embed_documents(["doc"])
    embedder.embed_query("how?")
    assert model.received == ["doc", "Q: how?"]


def test_default_model_has_its_query_prefix():
    assert QUERY_PREFIXES[Settings(_env_file=None).embed_model].startswith("Instruct: ")
    assert QUERY_PREFIXES["BAAI/bge-small-en-v1.5"] == BGE_QUERY_PREFIX


# ---------- The real model (skipped until it's been downloaded once) ----------

MODEL_CACHE = Path("models/models--Qdrant--bge-small-en-v1.5-onnx-Q")


@pytest.mark.skipif(not MODEL_CACHE.exists(), reason="bge-small not downloaded yet")
def test_real_model_puts_related_text_closer():
    from fastembed import TextEmbedding

    model = TextEmbedding("BAAI/bge-small-en-v1.5", cache_dir="models")
    embedder = Embedder(model, dim=384, query_prefix=BGE_QUERY_PREFIX)
    docs = embedder.embed_documents(
        [
            "We rotate on-call weekly and write a handover doc at the end of each shift.",
            "My notice period is 90 days and the new company wants me to join in 30.",
        ]
    )
    query = embedder.embed_query("how do teams organise on-call rotations?")

    def cosine(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    assert docs.shape == (2, 384)
    assert cosine(query, docs[0]) > cosine(query, docs[1])


class FakeEmbeddingsAPI:
    """Stands in for client.embeddings: vector = [len(text)], returned in reverse order."""

    def __init__(self):
        self.calls = []

    def create(self, model, input, dimensions, extra_body):
        from types import SimpleNamespace as NS

        self.calls.append((model, list(input), dimensions))
        data = [NS(index=i, embedding=[float(len(t))]) for i, t in enumerate(input)]
        return NS(data=data[::-1], usage=NS(cost=0.001))


def api_model(workers=3):
    from types import SimpleNamespace as NS

    from reddit_rag.embedding import OpenRouterModel

    api = FakeEmbeddingsAPI()
    return OpenRouterModel(NS(embeddings=api), "qwen/qwen3-embedding-8b", 1, workers), api


def test_api_model_keeps_order_across_batches_and_adds_up_cost():
    model, api = api_model()
    texts = ["a" * n for n in range(1, 8)]
    assert [v[0] for v in model.embed(texts, batch_size=3)] == [1, 2, 3, 4, 5, 6, 7]
    assert len(api.calls) == 3 and all(c[2] == 1 for c in api.calls)  # dimensions passed
    assert model.cost_usd == pytest.approx(0.003)


def test_api_model_through_embedder():
    model, _ = api_model()
    vectors = Embedder(model, dim=1, batch_size=2).embed_documents(["ccc", "a", "bb"])
    assert vectors[:, 0].tolist() == [3, 1, 2]


def test_qwen_has_a_query_instruction():
    assert QUERY_PREFIXES["qwen/qwen3-embedding-8b"].startswith("Instruct: ")


@pytest.mark.parametrize(
    "lengths, max_count, max_chars, expected",
    [([1, 1, 1, 1, 1], 2, 100, [2, 2, 1]),  # count limit
     ([4, 4, 4, 4], 10, 9, [2, 2]),  # size limit
     ([20, 1, 1], 10, 9, [1, 2]),  # one text over the limit gets its own batch
     ([], 3, 10, [])],
)  # fmt: skip
def test_make_batches(lengths, max_count, max_chars, expected):
    from reddit_rag.embedding import make_batches

    texts = ["x" * n for n in lengths]
    batches = make_batches(texts, max_count, max_chars)
    assert [len(b) for b in batches] == expected
    assert [t for b in batches for t in b] == texts  # nothing lost, order kept


def test_embed_document_has_no_query_instruction():
    model = FakeModel()
    embedder = Embedder(model, dim=3, query_prefix="Instruct: ")
    embedder.embed_document("abc")
    embedder.embed_query("abc")
    assert model.received == ["abc", "Instruct: abc"]
