"""Turn threads into chunks: the pieces of text we search over.

Each chunk becomes one row in the `chunks` table (for BM25) and one vector in
Qdrant (for semantic search). Two kinds:
- post chunk:    the post's title + body                     (task 5.1)
- comment chunk: a comment plus context from its thread      (task 5.2)

A comment alone is often meaningless ("Rotate weekly."), so a comment chunk
starts with short context: what the thread is about, and what it replies to.

Chunk text is cleaned up for search (see `search_text`). The original text stays
untouched in the `threads` and `comments` tables; that's what we show and cite.
"""

import re
from dataclasses import dataclass
from datetime import datetime

# Reddit pads blank lines with a zero-width space, written as an HTML entity.
ZERO_WIDTH_SPACE = re.compile(r"&#x200B;|\u200b", re.IGNORECASE)

# Image links pasted into posts, e.g. https://preview.redd.it/6g9b...png?width=986&format=png
IMAGE_URL = re.compile(r"https?://(?:preview|i)\.redd\.it/\S+")

THREE_OR_MORE_NEWLINES = re.compile(r"\n{3,}")
WHITESPACE = re.compile(r"\s+")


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


def snippet(text: str, max_chars: int) -> str:
    """A one-line preview: whitespace squashed, cut at a word boundary, '…' if cut."""
    text = WHITESPACE.sub(" ", search_text(text)).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0] or text[:max_chars]  # one giant word: hard cut
    return cut.rstrip(" .,;:") + "…"


def thread_context(thread: dict, max_chars: int) -> str:
    """What the thread is about: the title, or the opening of the body if mods removed the title.

    Empty when both are gone; the comment chunk then has no thread line.
    """
    return snippet(thread["title"] or thread["body"], max_chars)


def comment_chunk(
    thread: dict, comment: dict, parent: dict | None, context_chars: int
) -> Chunk | None:
    """One comment with context, e.g.

        Thread: How do you handle on-call?
        Replying to: We rotate weekly, but the handover is always messy…

        Write a runbook and make the handover a 15 minute call.

    - "Thread:" is the title (or the body's opening when mods removed the title).
    - "Replying to:" is the parent comment, left out for top-level comments:
      those reply to the post, which the thread line already covers.
    Returns None if the comment has no text left after cleanup.
    """
    body = search_text(comment["body"])
    if not body:
        return None

    header = []
    if context := thread_context(thread, context_chars):
        header.append(f"Thread: {context}")
    if parent is not None and (reply_to := snippet(parent["body"], context_chars)):
        header.append(f"Replying to: {reply_to}")
    text = "\n".join(header) + "\n\n" + body if header else body

    return Chunk(
        thread_id=thread["id"],
        comment_id=comment["id"],
        chunk_type="comment",
        part=0,
        text=text,
        subreddit=thread["subreddit"],
        created_utc=comment["created_utc"],
    )


def thread_chunks(thread: dict, comments: list[dict], context_chars: int) -> list[Chunk]:
    """All chunks for one thread: the post chunk (if any), then one per comment.

    `comments` are rows from the `comments` table for this thread. A parent we
    can't find (shouldn't happen after 4.3) just means no "Replying to" line.
    """
    by_id = {c["id"]: c for c in comments}
    chunks = [post_chunk(thread)]
    for comment in comments:
        parent = by_id.get(comment["parent_comment_id"]) if comment["parent_comment_id"] else None
        chunks.append(comment_chunk(thread, comment, parent, context_chars))
    return [c for c in chunks if c is not None]
