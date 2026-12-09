"""Cleaning rules: decide which posts, comments and threads are worth indexing.

Anything we index can come back as a search result, so junk here means junk in
answers. Each rule is a small function so it can be tested on its own.

The thresholds were picked by profiling October 2026 (see docs/data-notes.md):
- Most posts get removed by mods (66% in developersIndia, 85% in ExperiencedDevs),
  but their comments are often good, so a removed post doesn't kill its thread.
- A plain "score <= 1" cutoff threw away too many real answers (score 1 is just
  the starting score). Short AND unvoted is what's actually junk.
"""

import re
from dataclasses import dataclass

from reddit_rag.config import Settings

# What Reddit puts in place of text that is gone.
GONE_TEXT = frozenset({"[removed]", "[deleted]"})

# Titles of removed posts, e.g. "[ Removed by moderator ]", "[ Removed by Reddit ]".
REMOVED_TITLE = re.compile(r"^\[ ?(removed by .+?|deleted by user) ?\]$", re.IGNORECASE)

# Accounts that only post automated notices ("post removed", "flair not allowed today").
BOTS = frozenset({"AutoModerator", "expdevsmodbot", "experienceddevsb"})

# Flairs whose posts are almost all self-promotion. Matched by prefix, because
# Reddit adds emoji codes: "I Made This :snoo_wink:".
SELF_PROMO_FLAIRS = ("I Made This",)


@dataclass(frozen=True)
class Rules:
    """The tunable thresholds. Defaults live in config.py (CLEAN_* env vars)."""

    min_comment_score: int
    long_comment_chars: int
    min_thread_comments: int

    @classmethod
    def from_settings(cls, settings: Settings) -> "Rules":
        return cls(
            min_comment_score=settings.clean_min_comment_score,
            long_comment_chars=settings.clean_long_comment_chars,
            min_thread_comments=settings.clean_min_thread_comments,
        )


# ---------- Small checks ----------


def is_gone(text: str | None) -> bool:
    """True for removed/deleted text."""
    return (text or "").strip() in GONE_TEXT


def is_bot(item: dict) -> bool:
    """True for bot accounts and for anything posted as an official mod notice."""
    return item.get("author") in BOTS or item.get("distinguished") == "moderator"


def is_self_promo(post: dict) -> bool:
    return (post.get("link_flair_text") or "").startswith(SELF_PROMO_FLAIRS)


def is_low_quality(comment: dict, rules: Rules) -> bool:
    """Unvoted AND short, or downvoted. 'please elaborate' goes; a long unvoted answer stays."""
    score = comment["score"]
    if score >= rules.min_comment_score:
        return False
    return score < 1 or len(comment["body"].strip()) < rules.long_comment_chars


# ---------- Decisions ----------


def comment_drop_reason(comment: dict, rules: Rules) -> str | None:
    """Why this comment should be dropped, or None to keep it.

    Returning a reason (not just True/False) lets us count what each rule removed.
    """
    if is_gone(comment["body"]):
        return "removed"
    if is_bot(comment):
        return "bot"
    if is_low_quality(comment, rules):
        return "low_quality"
    return None


def post_drop_reason(post: dict) -> str | None:
    """Why this whole thread should be dropped up front, or None to keep going.

    A removed post is NOT dropped here: its comments may still be useful.
    Neither is a bot's post: AutoModerator posts the weekly megathreads
    ("Ask Experienced Devs Weekly Thread"), which hold hundreds of human comments.
    """
    if is_self_promo(post):
        return "self_promo"
    return None


def clean_post(post: dict) -> dict:
    """Copy of the post with removed text blanked out.

    developersIndia keeps the real title when a post is removed; ExperiencedDevs
    replaces it with "[ Removed by moderator ]". Blank whatever is gone, keep the rest.
    """
    title = post.get("title") or ""
    body = post.get("selftext") or ""
    return {
        **post,
        "title": "" if REMOVED_TITLE.match(title.strip()) else title,
        "selftext": "" if is_gone(body) else body,
    }


def keep_thread(kept_comments: int, rules: Rules) -> bool:
    """A thread with no surviving answers rarely answers anyone's question."""
    return kept_comments >= rules.min_thread_comments
