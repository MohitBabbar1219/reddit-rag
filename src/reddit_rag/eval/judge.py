"""LLM judge: scores an answer for faithfulness and relevance.

Faithfulness (catches hallucinations): the judge splits the answer into claims
and checks each against the sources:
    supported            the source(s) it cites say this
    supported_elsewhere  true per another source, but the citation points to the wrong one
    unsupported          no source says this (invented, or a distortion)
  faithfulness      = (supported + supported_elsewhere) / claims    "is it backed at all?"
  citation_accuracy = supported / claims                            "is it backed where it says?"

Relevance (does it answer what was asked?): the judge sees only the question
and the answer, NOT the sources, and scores 1-5; we map that to 0-1.

Refusals ("not enough information") have no claims to check: faithfulness is
None and they're counted separately. The judge is a different model family
from the answer model (config: JUDGE_MODEL).
"""

from collections.abc import Sequence
from dataclasses import dataclass

from reddit_rag.answer import format_source, is_refusal
from reddit_rag.config import get_settings
from reddit_rag.llm import LLMError, chat, parse_json
from reddit_rag.search.fetch import Source

VERDICTS = ("supported", "supported_elsewhere", "unsupported")

FAITHFULNESS_PROMPT = """You check whether an answer is faithful to its sources. The answer was \
written from numbered Reddit sources and cites them like [2] or [1][4].

Split the answer into its individual claims: every statement about what someone said, \
recommended, experienced, or a fact/number. Skip pure framing with no content \
("These are personal opinions", "The sources don't cover X", headings).

For each claim, compare it with the sources and give one verdict:
- "supported": the source(s) it cites say this (paraphrase is fine; small wording \
differences are fine).
- "supported_elsewhere": the cited source doesn't say it, but another source does \
(wrong citation), or it cites nothing but a source says it.
- "unsupported": no source says this, the claim distorts what a source says (wrong \
number, wrong direction, overgeneralised), or it credits someone's words to the wrong person. \
Note: a comment's "Replying to:" line quotes the PARENT comment, not the comment's author.

Be strict but fair: judge meaning, not wording.

Reply with JSON only:
{"claims": [{"claim": "<short>", "cited": [<numbers>], "verdict": "<verdict>", \
"why": "<under 15 words>"}]}"""

RELEVANCE_PROMPT = """You rate how well an answer addresses the question asked. You don't \
see the sources, and you don't judge whether facts are true: only whether this answers \
what was asked.

5 = directly and fully answers the question
4 = answers it, with minor gaps or some padding
3 = partly answers it, or mostly about something nearby
2 = barely touches the question
1 = doesn't answer it (off-topic, or says it can't answer)

Reply with JSON only: {"score": <1-5>, "why": "<under 20 words>"}"""


# Structured-output schemas: the judge's reply must match these exactly.
CLAIMS_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["claims"],
    "properties": {"claims": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["claim", "cited", "verdict", "why"],
        "properties": {
            "claim": {"type": "string"},
            "cited": {"type": "array", "items": {"type": "integer"}},
            "verdict": {"type": "string", "enum": list(VERDICTS)},
            "why": {"type": "string"},
        },
    }}},
}  # fmt: skip
RELEVANCE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["score", "why"],
    "properties": {"score": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
                   "why": {"type": "string"}},
}  # fmt: skip


@dataclass(frozen=True)
class Faithfulness:
    score: float | None  # (supported + supported_elsewhere) / claims; None for refusals
    citation_accuracy: float | None  # supported / claims
    claims: list[dict]  # the judge's per-claim verdicts, kept for spot-checks
    cost_usd: float


@dataclass(frozen=True)
class Relevance:
    score: float  # 0-1, from the judge's 1-5
    raw: int  # the judge's 1-5
    why: str
    cost_usd: float


def judge_faithfulness(
    answer: str, sources: Sequence[Source], model: str | None = None
) -> Faithfulness:
    if is_refusal(answer) or not sources:
        return Faithfulness(score=None, citation_accuracy=None, claims=[], cost_usd=0.0)
    numbered = "\n\n---\n\n".join(format_source(n, s) for n, s in enumerate(sources, start=1))
    reply = chat(
        [{"role": "system", "content": FAITHFULNESS_PROMPT},
         {"role": "user", "content": f"Sources:\n\n{numbered}\n\n===\n\nAnswer:\n{answer}"}],
        model or get_settings().judge_model, max_tokens=4000, json_schema=CLAIMS_SCHEMA,
    )  # fmt: skip
    claims = parse_json(reply.text).get("claims", [])
    claims = [c for c in claims if isinstance(c, dict) and c.get("verdict") in VERDICTS]
    if not claims:  # an answer with content but no claims means the judge failed
        raise LLMError(f"judge returned no usable claims: {reply.text[:200]!r}")
    verdicts = [c["verdict"] for c in claims]
    return Faithfulness(
        score=(len(verdicts) - verdicts.count("unsupported")) / len(verdicts),
        citation_accuracy=verdicts.count("supported") / len(verdicts),
        claims=claims,
        cost_usd=reply.cost_usd or 0.0,
    )


def judge_relevance(question: str, answer: str, model: str | None = None) -> Relevance:
    reply = chat(
        [{"role": "system", "content": RELEVANCE_PROMPT},
         {"role": "user", "content": f"Question: {question}\n\nAnswer:\n{answer}"}],
        model or get_settings().judge_model, max_tokens=300, json_schema=RELEVANCE_SCHEMA,
    )  # fmt: skip
    data = parse_json(reply.text)
    raw = data.get("score")
    if not isinstance(raw, int) or not 1 <= raw <= 5:
        raise LLMError(f"judge gave an invalid relevance score: {raw!r}")
    return Relevance(
        score=(raw - 1) / 4, raw=raw, why=str(data.get("why", "")),
        cost_usd=reply.cost_usd or 0.0,
    )  # fmt: skip
