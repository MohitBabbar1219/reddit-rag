"""Tests for llm.py against a fake OpenRouter (httpx MockTransport): no network, no key."""

import json

import httpx
import openai
import pytest
from openai import OpenAI

from reddit_rag.config import Settings
from reddit_rag.llm import LLMError, chat, make_client, parse_json

MESSAGES = [{"role": "user", "content": "hi"}]


def completion(content="Hello!", finish_reason="stop", cost=0.0012):
    usage = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
    if cost is not None:
        usage["cost"] = cost
    return {
        "id": "gen-1", "object": "chat.completion", "created": 0, "model": "z-ai/glm-5.4",
        "choices": [{"index": 0, "finish_reason": finish_reason,
                     "message": {"role": "assistant", "content": content}}],
        "usage": usage,
    }  # fmt: skip


def fake_client(responses, seen=None, max_retries=2):
    """A client whose server returns `responses` in turn: (status, json body)."""
    queue = list(responses)

    def handler(request: httpx.Request):
        if seen is not None:
            seen.append(json.loads(request.content))
        status, body = queue.pop(0)
        return httpx.Response(status, json=body, headers={"retry-after-ms": "1"})

    return OpenAI(
        api_key="test", base_url="https://fake.test/api/v1", max_retries=max_retries,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )  # fmt: skip


def test_returns_text_tokens_and_cost():
    reply = chat(MESSAGES, "z-ai/glm-5.4", client=fake_client([(200, completion("  Hello!\n"))]))
    assert reply.text == "Hello!"
    assert (reply.model, reply.input_tokens, reply.output_tokens) == ("z-ai/glm-5.4", 10, 3)
    assert reply.cost_usd == 0.0012
    assert reply.seconds >= 0


def test_sends_model_settings_and_asks_for_cost():
    seen = []
    chat(MESSAGES, "m", max_tokens=50, client=fake_client([(200, completion())], seen))
    body = seen[0]
    assert (body["model"], body["max_tokens"], body["temperature"]) == ("m", 50, 0.0)
    assert body["reasoning"] == {"effort": "minimal"}
    assert body["usage"] == {"include": True}


def test_reasoning_effort_none_uses_the_model_default():
    seen = []
    chat(MESSAGES, "m", reasoning_effort=None, client=fake_client([(200, completion())], seen))
    assert "reasoning" not in seen[0]


def test_cost_missing_is_none():
    reply = chat(MESSAGES, "m", client=fake_client([(200, completion(cost=None))]))
    assert reply.cost_usd is None


def test_retries_rate_limits_and_server_errors():
    responses = [
        (429, {"error": "slow down"}),
        (502, {"error": "bad gateway"}),
        (200, completion()),
    ]
    assert chat(MESSAGES, "m", client=fake_client(responses)).text == "Hello!"


def test_gives_up_after_max_retries():
    responses = [(503, {"error": "down"})] * 3
    with pytest.raises(openai.InternalServerError):
        chat(MESSAGES, "m", client=fake_client(responses, max_retries=2))


def test_does_not_retry_a_bad_key():
    responses = [(401, {"error": "bad key"}), (200, completion())]
    with pytest.raises(openai.AuthenticationError):
        chat(MESSAGES, "m", client=fake_client(responses))


@pytest.mark.parametrize("content", [None, "", "   "])
def test_empty_answer_is_an_error(content):
    with pytest.raises(LLMError, match="finish_reason=length"):
        chat(MESSAGES, "m", client=fake_client([(200, completion(content, "length"))]))


def test_needs_a_key():
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        make_client(Settings(_env_file=None, openrouter_api_key=None))


def test_client_uses_settings():
    settings = Settings(_env_file=None, openrouter_api_key="k", llm_timeout_s=5, llm_max_retries=1)
    client = make_client(settings)
    assert str(client.base_url).startswith("https://openrouter.ai/api/v1")
    assert (client.timeout, client.max_retries) == (5, 1)


def test_json_schema_is_sent_as_structured_output():
    seen = []
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    chat(MESSAGES, "m", json_schema=schema, client=fake_client([(200, completion("{}"))], seen))
    assert seen[0]["response_format"] == {
        "type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": schema},
    }  # fmt: skip


def test_parse_json_broken_json_is_an_llm_error():
    with pytest.raises(LLMError, match="broken JSON"):
        parse_json('{"claims": [{"claim": "he said "hi""}]}')
