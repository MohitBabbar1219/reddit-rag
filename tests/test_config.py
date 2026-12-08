import pytest
from pydantic import ValidationError

from reddit_rag.config import Settings


def make_settings(**overrides) -> Settings:
    # _env_file=None: ignore any real .env on this machine so tests are repeatable
    return Settings(_env_file=None, **overrides)


def test_defaults():
    s = make_settings()
    assert s.rrf_k == 60
    assert s.final_top_k == 8
    assert s.hyde_enabled is False
    assert s.openrouter_api_key is None


def test_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("RRF_K", "30")
    monkeypatch.setenv("HYDE_ENABLED", "true")
    s = make_settings()
    assert s.rrf_k == 30  # string "30" from env becomes int 30
    assert s.hyde_enabled is True  # string "true" becomes bool True


def test_api_key_is_hidden_when_printed(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret")
    s = make_settings()
    assert "sk-or-secret" not in repr(s)
    assert s.openrouter_api_key.get_secret_value() == "sk-or-secret"


def test_invalid_value_fails_fast(monkeypatch):
    monkeypatch.setenv("FINAL_TOP_K", "0")  # must be > 0
    with pytest.raises(ValidationError):
        make_settings()
