"""Turn the [n] markers in an answer into links to the Reddit sources.

The prompt (answer.py) asks for [2] or [1][4], but models also write [1, 4] or
[1-3]. All of these are understood. Every marker is rewritten in one style,
[1][4], so the UI can link each number.

Numbers that don't match a source (e.g. [12] when there are 8 sources) are
removed from the text: a citation that points nowhere is worse than none.
How often that happens is worth tracking in evals (`invalid`).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from reddit_rag.search.fetch import Source

# [3]  [1, 4]  [1,4]  [1-3]  [1–3]   (not [image] or [text](link): those have no digits)
MARKER = re.compile(r"\[\s*\d+\s*(?:[-–,]\s*\d+\s*)*\]")
MAX_RANGE = 20  # "[1-500]" shouldn't expand to 500 numbers


@dataclass(frozen=True)
class Citation:
    number: int  # as used in the answer text, e.g. 3 for [3]
    url: str
    subreddit: str
    thread_title: str
    chunk_type: str  # "post" or "comment"


@dataclass(frozen=True)
class CitedAnswer:
    text: str  # answer with markers normalised to [1][4] and invalid numbers removed
    citations: list[Citation]  # each cited source once, in order of first mention
    invalid: list[int]  # numbers the model cited that don't exist


def marker_numbers(marker: str) -> list[int]:
    """'[1, 3-5]' -> [1, 3, 4, 5]"""
    numbers = []
    for part in marker.strip("[]").split(","):
        bounds = [int(n) for n in re.split(r"[-–]", part)]
        if len(bounds) == 2 and 0 <= bounds[1] - bounds[0] < MAX_RANGE:
            numbers.extend(range(bounds[0], bounds[1] + 1))
        else:
            numbers.extend(bounds)
    return numbers


def resolve_citations(answer: str, sources: Sequence[Source]) -> CitedAnswer:
    valid_range = range(1, len(sources) + 1)
    order: list[int] = []  # valid numbers, first mention first
    invalid: list[int] = []

    def rewrite(match: re.Match) -> str:
        kept = []
        for n in marker_numbers(match.group()):
            if n not in valid_range:
                invalid.append(n)
            elif n not in kept:
                kept.append(n)
                if n not in order:
                    order.append(n)
        return "".join(f"[{n}]" for n in kept)

    text = MARKER.sub(rewrite, answer)
    # A marker removed entirely can leave "claim ." or "claim  and": tidy the gap
    # (only after a word, so markdown indentation at the start of a line is kept)
    text = re.sub(r"(?<=\S)[ \t]+([.,;:!?)])", r"\1", text)
    text = re.sub(r"(?<=\S)[ \t]{2,}", " ", text)

    citations = [
        Citation(
            number=n,
            url=sources[n - 1].url,
            subreddit=sources[n - 1].subreddit,
            thread_title=sources[n - 1].thread_title,
            chunk_type=sources[n - 1].chunk_type,
        )
        for n in order
    ]
    return CitedAnswer(text=text, citations=citations, invalid=sorted(set(invalid)))
