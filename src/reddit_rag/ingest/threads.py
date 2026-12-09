"""Rebuild threads: each kept post with its kept comments, replies linked to parents.

How Reddit links things (IDs carry a type prefix):
    comment["link_id"]   = "t3_<post id>"     which post this comment is under
    comment["parent_id"] = "t3_<post id>"     a top-level reply to the post, or
                           "t1_<comment id>"  a reply to another comment

Two problems this module solves:

1. Orphans. If a comment's parent was cleaned away (removed, bot, low quality),
   we re-link it to its nearest surviving ancestor, or to the post if none
   survived. Its text was a reply in that conversation, so that's the closest
   context we still have.

2. Comments from another month. A comment posted on 2 Oct can be under a post
   from 29 Sep. So we load ALL downloaded months of a subreddit together
   (see read_subreddit) and only then group comments under their posts.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from reddit_rag.ingest.clean import (
    Rules,
    clean_post,
    comment_drop_reason,
    keep_thread,
    post_drop_reason,
)
from reddit_rag.ingest.download import read_jsonl_zst


@dataclass
class Thread:
    post: dict  # cleaned post (removed title/body blanked)
    # Kept comments, oldest first. Each has an added "parent_comment_id":
    # the id of the comment it replies to, or None if it replies to the post.
    comments: list[dict] = field(default_factory=list)


def strip_prefix(fullname: str) -> str:
    """'t3_abc123' -> 'abc123'"""
    return fullname.split("_", 1)[1]


def nearest_kept_ancestor(
    comment_id: str, parent_of: dict[str, str | None], kept: dict[str, dict]
) -> str | None:
    """Walk up the reply chain until we find a comment we kept.

    `parent_of` has EVERY comment we read (kept or not), so we can walk through
    dropped ones. If the chain reaches the post, or a parent we never downloaded,
    the answer is None: attach to the post.
    """
    parent = parent_of.get(comment_id)
    seen: set[str] = set()
    while parent is not None and parent not in kept:
        if parent in seen:  # a loop should never happen; don't hang if it does
            return None
        seen.add(parent)
        parent = parent_of.get(parent)
    return parent


def build_threads(
    posts: Iterable[dict], comments: Iterable[dict], rules: Rules
) -> tuple[list[Thread], Counter]:
    """Clean posts and comments, then assemble threads.

    Returns the threads (in the order posts were given) and a Counter of what
    happened, e.g. {"comment_low_quality": 312, "comment_reparented": 40, ...}.
    """
    stats: Counter = Counter()

    kept_posts: dict[str, dict] = {}
    for post in posts:
        stats["post_read"] += 1
        reason = post_drop_reason(post)
        if reason:
            stats[f"post_dropped_{reason}"] += 1
        else:
            kept_posts[post["id"]] = clean_post(post)

    parent_of: dict[str, str | None] = {}
    kept: dict[str, dict] = {}
    for comment in comments:
        stats["comment_read"] += 1
        parent = comment["parent_id"]
        parent_of[comment["id"]] = strip_prefix(parent) if parent.startswith("t1_") else None

        reason = comment_drop_reason(comment, rules)
        if reason is None and strip_prefix(comment["link_id"]) not in kept_posts:
            # Post was dropped (e.g. self-promo) or is from a month we didn't download
            reason = "no_post"
        if reason:
            stats[f"comment_dropped_{reason}"] += 1
        else:
            kept[comment["id"]] = comment

    by_post: dict[str, list[dict]] = defaultdict(list)
    for comment in kept.values():
        parent = nearest_kept_ancestor(comment["id"], parent_of, kept)
        if parent != parent_of[comment["id"]]:
            stats["comment_reparented"] += 1
        by_post[strip_prefix(comment["link_id"])].append({**comment, "parent_comment_id": parent})

    threads = []
    for post_id, post in kept_posts.items():
        thread_comments = sorted(by_post.get(post_id, []), key=lambda c: int(c["created_utc"]))
        if keep_thread(len(thread_comments), rules):
            threads.append(Thread(post=post, comments=thread_comments))
        else:
            stats["thread_dropped_too_few_comments"] += 1
            stats["comment_dropped_thread_dropped"] += len(thread_comments)

    stats["thread_kept"] = len(threads)
    stats["comment_kept"] = sum(len(t.comments) for t in threads)
    return threads, stats


def read_subreddit(data_dir: Path, subreddit: str, kind: str) -> Iterator[dict]:
    """Every downloaded month of one kind ("posts" or "comments"), oldest month first."""
    folder = data_dir / "raw" / subreddit.lower() / kind
    for path in sorted(folder.glob("*.jsonl.zst")):  # .tmp files (unfinished) don't match
        yield from read_jsonl_zst(path)
