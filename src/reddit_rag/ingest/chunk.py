"""Turn threads into chunks: the pieces of text we search over.

Each chunk becomes one row in the `chunks` table (for BM25) and one vector in
Qdrant (for semantic search). Two kinds:
- post chunk:    the post's title + body                     (task 5.1)
- comment chunk: a comment plus context from its thread      (task 5.2)

Long text is split into parts (task 5.3), each repeating the same header
(title, or Thread/Replying lines) so every part makes sense on its own.

A comment alone is often meaningless ("Rotate weekly."), so a comment chunk
starts with short context: what the thread is about, and what it replies to.

Chunk text is cleaned up for search (see `search_text`). The original text stays
untouched in the `threads` and `comments` tables; that's what we show and cite.
"""

import re
import uuid
from dataclasses import dataclass
from datetime import datetime

from reddit_rag.config import Settings

# Reddit pads blank lines with a zero-width space, written as an HTML entity.
ZERO_WIDTH_SPACE = re.compile(r"&#x200B;|\u200b", re.IGNORECASE)

# Image links pasted into posts, e.g. https://preview.redd.it/6g9b...png?width=986&format=png
IMAGE_URL = re.compile(r"https?://(?:preview|i)\.redd\.it/\S+")

THREE_OR_MORE_NEWLINES = re.compile(r"\n{3,}")
WHITESPACE = re.compile(r"\s+")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


# Fixed namespace for chunk IDs. Never change it: every existing ID would change.
CHUNK_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "reddit-rag/chunk")


def chunk_id(thread_id: str, comment_id: str | None, part: int) -> uuid.UUID:
    """The same chunk always gets the same ID, on every run and every machine.

    Built from WHAT the chunk is (which post or comment, which part), not from
    its text: when a score or a cleaning rule changes and we re-run, the chunk
    keeps its ID, so Postgres and Qdrant update it instead of adding a duplicate.
    The same ID is used as the point ID in Qdrant.
    """
    return uuid.uuid5(CHUNK_ID_NAMESPACE, f"{thread_id}/{comment_id or ''}/{part}")


@dataclass(frozen=True)
class Sizes:
    """Length limits, in characters. Defaults live in config.py (CHUNK_* env vars)."""

    context_chars: int  # max length of each "Thread:" / "Replying to:" line
    max_chars: int  # max length of a whole chunk; longer text is split into parts

    @classmethod
    def from_settings(cls, settings: Settings) -> "Sizes":
        return cls(settings.chunk_context_chars, settings.chunk_max_chars)


@dataclass(frozen=True)
class Chunk:
    """One searchable piece of text. Fields match the `chunks` table."""

    thread_id: str
    comment_id: str | None  # None for a post chunk
    chunk_type: str  # "post" or "comment"
    part: int  # 0, 1, 2... when long text is split (task 5.3)
    text: str
    subreddit: str
    created_utc: datetime

    @property
    def id(self) -> uuid.UUID:
        return chunk_id(self.thread_id, self.comment_id, self.part)


def search_text(text: str) -> str:
    """Strip what only adds noise to search: invisible fillers, image URLs, extra blank lines."""
    text = ZERO_WIDTH_SPACE.sub("", text)
    text = IMAGE_URL.sub("[image]", text)
    text = THREE_OR_MORE_NEWLINES.sub("\n\n", text)
    return text.strip()


# ---------- Splitting long text (5.3) ----------


def pack(units: list[str], separator: str, max_chars: int) -> list[str]:
    """Join units into as few strings as possible, none longer than max_chars.

    Every unit must already fit in max_chars on its own.
    """
    parts: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}{separator}{unit}" if current else unit
        if len(candidate) <= max_chars:
            current = candidate
        else:
            parts.append(current)
            current = unit
    if current:
        parts.append(current)
    return parts


def split_words(text: str, max_chars: int) -> list[str]:
    """Last resort: split at spaces. A single word longer than max_chars is cut."""
    words: list[str] = []
    for word in text.split():
        words.extend(word[i : i + max_chars] for i in range(0, len(word), max_chars))
    return pack(words, " ", max_chars)


def split_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """A paragraph that's too long: split at sentence ends, then at spaces if needed."""
    if len(paragraph) <= max_chars:
        return [paragraph]
    sentences: list[str] = []
    for sentence in SENTENCE_END.split(paragraph):
        sentences.extend(
            split_words(sentence, max_chars) if len(sentence) > max_chars else [sentence]
        )
    return pack(sentences, " ", max_chars)


def split_text(text: str, max_chars: int) -> list[str]:
    """Split text into parts of at most max_chars, preferring paragraph boundaries.

    Order of preference: between paragraphs, then between sentences, then
    between words. Short text comes back unchanged as a single part.
    """
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    for paragraph in keep_headings_attached(text.split("\n\n")):
        pieces.extend(split_paragraph(paragraph, max_chars))
    return pack(pieces, "\n\n", max_chars)


def keep_headings_attached(paragraphs: list[str]) -> list[str]:
    """Glue a markdown heading ("# Job market today") to the paragraph after it,
    so a part never ends with a heading whose section is in the next part."""
    merged: list[str] = []
    pending = ""
    for paragraph in paragraphs:
        if paragraph.lstrip().startswith("#"):
            pending = f"{pending}\n\n{paragraph}" if pending else paragraph
            continue
        merged.append(f"{pending}\n\n{paragraph}" if pending else paragraph)
        pending = ""
    if pending:
        merged.append(pending)
    return merged


def make_chunks(
    header: str, body: str, sizes: Sizes, *, thread: dict, comment: dict | None
) -> list[Chunk]:
    """Header + body, split into parts if too long. Each part repeats the header."""
    # Room left for the body; never less than half a chunk, even with a long header.
    room = max(sizes.max_chars - len(header) - 2, sizes.max_chars // 2)
    return [
        Chunk(
            thread_id=thread["id"],
            comment_id=comment["id"] if comment else None,
            chunk_type="comment" if comment else "post",
            part=part,
            text=f"{header}\n\n{text}" if header else text,
            subreddit=thread["subreddit"],
            created_utc=(comment or thread)["created_utc"],
        )
        for part, text in enumerate(split_text(body, room))
    ]


# ---------- Posts (5.1) ----------


def post_chunks(thread: dict, sizes: Sizes) -> list[Chunk]:
    """The post: title, blank line, body. Long bodies are split, title repeated on each part.

    `thread` is a row from the `threads` table (as a dict).
    Returns [] when both title and body were removed; the comments still get chunks.
    """
    title, body = search_text(thread["title"]), search_text(thread["body"])
    if title and body:
        return make_chunks(title, body, sizes, thread=thread, comment=None)
    if title or body:
        return make_chunks("", title or body, sizes, thread=thread, comment=None)
    return []


# ---------- Comments (5.2) ----------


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


def comment_chunks(thread: dict, comment: dict, parent: dict | None, sizes: Sizes) -> list[Chunk]:
    """One comment with context, e.g.

        Thread: How do you handle on-call?
        Replying to: We rotate weekly, but the handover is always messy…

        Write a runbook and make the handover a 15 minute call.

    - "Thread:" is the title (or the body's opening when mods removed the title).
    - "Replying to:" is the parent comment, left out for top-level comments:
      those reply to the post, which the thread line already covers.
    Returns [] if the comment has no text left after cleanup.
    """
    body = search_text(comment["body"])
    if not body:
        return []

    header = []
    if context := thread_context(thread, sizes.context_chars):
        header.append(f"Thread: {context}")
    if parent is not None and (reply_to := snippet(parent["body"], sizes.context_chars)):
        header.append(f"Replying to: {reply_to}")
    return make_chunks("\n".join(header), body, sizes, thread=thread, comment=comment)


# ---------- Whole thread ----------


def thread_chunks(thread: dict, comments: list[dict], sizes: Sizes) -> list[Chunk]:
    """All chunks for one thread: the post's parts, then each comment's parts.

    `comments` are rows from the `comments` table for this thread. A parent we
    can't find (shouldn't happen after 4.3) just means no "Replying to" line.
    """
    by_id = {c["id"]: c for c in comments}
    chunks = post_chunks(thread, sizes)
    for comment in comments:
        parent = by_id.get(comment["parent_comment_id"]) if comment["parent_comment_id"] else None
        chunks.extend(comment_chunks(thread, comment, parent, sizes))
    return chunks
