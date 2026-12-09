"""Turn threads into chunks: the pieces of text we search over.

Each chunk becomes one row in the `chunks` table (for BM25) and one vector in
Qdrant (for semantic search). Two kinds:
- post chunk:    the post's title + body                     (task 5.1)
- comment chunk: a comment plus context from its thread      (task 5.2)

Chunk text is cleaned up for search (see `search_text`). The original text stays
untouched in the `threads` and `comments` tables; that's what we show and cite.
"""

import re
from dataclasses import dataclass
from datetime import datetime

# Reddit pads blank lines with a zero-width space, written as an HTML entity.
ZERO_WIDTH_SPACE = re.compile(r"&#x200B;|​", re.IGNORECASE)

# Image links pasted into posts, e.g. https://preview.redd.it/6g9b...png?width=986&format=png
IMAGE_URL = re.compile(r"https?://(?:preview|i)\.redd\.it/\S+")

THREE_OR_MORE_NEWLINES = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class Chunk:
    """One searchable piece of text. Fields match the `chunks` table (the id comes in 5.4)."""

    thread_id: str
    comment_id: str | None  # None for a post chunk
    chunk_type: str  # "post" or "comment"
    part: int  # 0, 1, 2... when long text is split (task 5.3)
    text: str
    subreddit: str
    created_utc: datetime


def search_text(text: str) -> str:
    """Strip what only adds noise to search: invisible fillers, image URLs, extra blank lines."""
    text = ZERO_WIDTH_SPACE.sub("", text)
    text = IMAGE_URL.sub("[image]", text)
    text = THREE_OR_MORE_NEWLINES.sub("\n\n", text)
    return text.strip()


def post_chunk(thread: dict) -> Chunk | None:
    """The post as one chunk: title, blank line, body.

    `thread` is a row from the `threads` table (as a dict).
    Returns None when there's no text left: both title and body were removed.
    The thread's comments still get their own chunks.
    """
    parts = [search_text(thread["title"]), search_text(thread["body"])]
    text = "\n\n".join(p for p in parts if p)
    if not text:
        return None
    return Chunk(
        thread_id=thread["id"],
        comment_id=None,
        chunk_type="post",
        part=0,
        text=text,
        subreddit=thread["subreddit"],
        created_utc=thread["created_utc"],
    )
