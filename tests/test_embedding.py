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
    assert QUERY_PREFIXES[Settings(_env_file=None).embed_model] == BGE_QUERY_PREFIX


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
