"""Tests for /health. The real databases are replaced with fakes,
so these run without Docker."""

from fastapi.testclient import TestClient

from reddit_rag.api.main import app
from reddit_rag.db import postgres, qdrant

client = TestClient(app)


def ok() -> None:
    pass


def down() -> None:
    raise ConnectionError("connection refused")


def test_health_ok_when_both_up(monkeypatch):
    monkeypatch.setattr(postgres, "ping", ok)
    monkeypatch.setattr(qdrant, "ping", ok)

    r = client.get("/health")

    assert r.status_code == 200
    assert r.json() == {"status": "ok", "postgres": "ok", "qdrant": "ok"}


def test_health_503_when_one_is_down(monkeypatch):
    monkeypatch.setattr(postgres, "ping", ok)
    monkeypatch.setattr(qdrant, "ping", down)

    r = client.get("/health")

    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "error"
    assert body["postgres"] == "ok"
    assert body["qdrant"] == "error: connection refused"
