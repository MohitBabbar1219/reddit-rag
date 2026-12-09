"""HyDE (Hypothetical Document Embeddings): search with a fake answer, not the question.

A question ("is it worth switching from service to product?") looks different from the
comments that answer it ("I did that move at 3 YOE, pay went up 60%..."). We ask a fast
LLM to write a short made-up Reddit comment answering the question, and search with that:
it uses the same words and style as real answers, so it lands closer to them.

The fake answer is ONLY used to search. It's never shown as an answer or sent to the
answer model: its facts may be invented, which is fine for finding similar text.

Risk (design doc 6.5): for precise questions ("TCS notice period buyout") the fake answer
can drift off-topic. That's why it's a toggle, and why the evals decide (9.5).
"""

from reddit_rag.config import get_settings
from reddit_rag.llm import Reply, chat

HYDE_PROMPT = """Write a short Reddit comment that answers the question below, as an \
experienced software engineer would reply on r/cscareerquestions, r/ExperiencedDevs or \
r/developersIndia.

- 60 to 120 words, plain text, no headings or lists.
- Casual and specific, like a real comment: personal experience, concrete details \
(company types, years of experience, numbers, tools).
- Keep the question's key words and names (companies, roles, technologies, countries).
- Don't say you're an AI, don't add disclaimers, don't repeat the question.

Question: {question}"""


def hypothetical_answer(question: str, model: str | None = None) -> Reply:
    """A made-up Reddit-style answer to search with. Raises LLMError if the model fails."""
    return chat(
        [{"role": "user", "content": HYDE_PROMPT.format(question=question.strip())}],
        model or get_settings().fast_model,
        max_tokens=300,  # ~120 words, with room to spare
        temperature=0.0,  # same question -> same search, as far as the model allows
    )
