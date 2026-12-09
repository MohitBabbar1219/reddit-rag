"""Calling LLMs through OpenRouter, with the `openai` SDK.

OpenRouter speaks the same API as OpenAI, so the official SDK works by just
pointing it at OpenRouter's URL. One key gives us every model (GLM, Claude, ...),
so switching the answer model is a config change.

Retries: the SDK retries timeouts, connection errors, 429 (rate limit) and 5xx
errors with exponential backoff, LLM_MAX_RETRIES times. Other errors (bad key,
unknown model) fail at once: retrying wouldn't help.
"""

import json
import re
import time
from dataclasses import dataclass
from functools import lru_cache

from openai import OpenAI

from reddit_rag.config import Settings, get_settings


class LLMError(RuntimeError):
    """The LLM call worked but gave nothing usable (e.g. an empty answer)."""


class LLMNotConfigured(RuntimeError):
    """No API key: the LLM can't be called at all."""


@dataclass(frozen=True)
class Reply:
    text: str
    model: str  # the model that actually answered
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # as charged by OpenRouter; None if it didn't say
    seconds: float


def make_client(settings: Settings) -> OpenAI:
    if settings.openrouter_api_key is None:
        raise LLMNotConfigured("OPENROUTER_API_KEY is not set (see .env.example)")
    return OpenAI(
        api_key=settings.openrouter_api_key.get_secret_value(),
        base_url=settings.openrouter_base_url,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )


@lru_cache
def get_client() -> OpenAI:
    """One shared client for the app (it keeps connections open between calls)."""
    return make_client(get_settings())


def chat(
    messages: list[dict],
    model: str,
    *,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    reasoning_effort: str | None = "minimal",
    json_mode: bool = False,
    json_schema: dict | None = None,
    client: OpenAI | None = None,
) -> Reply:
    """One chat completion. Returns the text plus tokens, cost and time.

    temperature 0: same question, (nearly) same answer, which evals need.
    reasoning_effort: how much GLM "thinks" before answering ("minimal", "low",
    "medium", "high"; None = the model's default). GLM on OpenRouter can't turn
    thinking off, but "minimal" cuts it to ~1 token. Tested in 7.5: the model's
    default used ~400 thinking tokens, making a short answer ~3x slower and ~8x
    pricier. Thinking tokens count toward max_tokens.
    json_mode: ask the model to reply with a JSON object (parse it with parse_json).
    json_schema: stricter: the reply MUST match this JSON schema ("structured outputs").
    Use it when a broken reply would be costly: plain JSON mode once gave the judge
    an unescaped quote that broke parsing (8.3).
    """
    client = client or get_client()
    started = time.monotonic()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        **response_format(json_mode, json_schema),
        extra_body={
            "usage": {"include": True},  # ask OpenRouter to report the cost
            **({"reasoning": {"effort": reasoning_effort}} if reasoning_effort else {}),
        },
    )
    seconds = time.monotonic() - started

    text = (response.choices[0].message.content or "").strip() if response.choices else ""
    if not text:
        reason = response.choices[0].finish_reason if response.choices else "no choices"
        raise LLMError(f"{model} returned an empty answer (finish_reason={reason})")

    usage = response.usage
    return Reply(
        text=text,
        model=response.model,
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
        cost_usd=getattr(usage, "cost", None),
        seconds=seconds,
    )


def response_format(json_mode: bool, json_schema: dict | None) -> dict:
    if json_schema:
        return {"response_format": {"type": "json_schema", "json_schema": {
            "name": "reply", "strict": True, "schema": json_schema,
        }}}  # fmt: skip
    return {"response_format": {"type": "json_object"}} if json_mode else {}


def parse_json(text: str) -> dict:
    """A JSON object from a model reply, even if wrapped in ```json fences or other text."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise LLMError(f"no JSON in reply: {text[:200]!r}")
    try:
        return json.loads(match.group())
    except json.JSONDecodeError as e:
        raise LLMError(f"broken JSON in reply ({e}): {text[:200]!r}") from e
