import pytest

from reddit_rag.config import Settings
from reddit_rag.ingest.clean import (
    Rules,
    clean_post,
    comment_drop_reason,
    is_bot,
    is_gone,
    is_self_promo,
    keep_thread,
    post_drop_reason,
)

RULES = Rules(min_comment_score=2, long_comment_chars=100, min_thread_comments=1)
LONG = (
    "I'm an embedded engineer on safety-critical systems. "
    "We use AI, but every change is tested to the hilt."
)


def comment(body="A useful answer", score=5, author="someone", distinguished=None):
    return {"body": body, "score": score, "author": author, "distinguished": distinguished}


def post(title="Title", selftext="Body", flair=None, author="someone", distinguished=None):
    return {
        "title": title,
        "selftext": selftext,
        "link_flair_text": flair,
        "author": author,
        "distinguished": distinguished,
    }


# ---------- Rules come from config ----------


def test_rules_from_settings_defaults():
    assert Rules.from_settings(Settings(_env_file=None)) == RULES


def test_rules_from_settings_env_override(monkeypatch):
    monkeypatch.setenv("CLEAN_MIN_COMMENT_SCORE", "3")
    assert Rules.from_settings(Settings(_env_file=None)).min_comment_score == 3


# ---------- Small checks ----------


@pytest.mark.parametrize("text", ["[removed]", "[deleted]", " [removed]\n"])
def test_is_gone(text):
    assert is_gone(text)


@pytest.mark.parametrize("text", ["", None, "I removed it", "[removed] but then more"])
def test_is_not_gone(text):
    assert not is_gone(text)


def test_known_bots_and_mod_notices_are_bots():
    assert is_bot(comment(author="AutoModerator"))
    assert is_bot(comment(author="expdevsmodbot"))
    assert is_bot(comment(author="a_human_mod", distinguished="moderator"))
    assert not is_bot(comment(author="regular_user"))


def test_self_promo_flair_matches_with_emoji_suffix():
    assert is_self_promo(post(flair="I Made This :snoo_wink:"))
    assert not is_self_promo(post(flair="Help"))
    assert not is_self_promo(post(flair=None))


# ---------- Comments ----------


def test_good_comment_is_kept():
    assert comment_drop_reason(comment(score=10), RULES) is None


def test_removed_comment():
    assert comment_drop_reason(comment(body="[removed]", score=50), RULES) == "removed"


def test_bot_comment():
    assert comment_drop_reason(comment(author="AutoModerator", score=1), RULES) == "bot"


def test_short_unvoted_comment_is_low_quality():
    assert comment_drop_reason(comment(body="please elaborate", score=1), RULES) == "low_quality"


def test_long_unvoted_comment_is_kept():
    assert len(LONG) >= 100
    assert comment_drop_reason(comment(body=LONG, score=1), RULES) is None


def test_short_upvoted_comment_is_kept():
    assert comment_drop_reason(comment(body="Cache reads are 90% off", score=3), RULES) is None


def test_downvoted_comment_is_dropped_even_if_long():
    assert comment_drop_reason(comment(body=LONG, score=0), RULES) == "low_quality"
    assert comment_drop_reason(comment(body=LONG, score=-4), RULES) == "low_quality"


def test_removed_wins_over_other_reasons():
    # Counted once, under the first rule that matches
    gone_bot = comment(body="[deleted]", author="AutoModerator", score=0)
    assert comment_drop_reason(gone_bot, RULES) == "removed"


# ---------- Posts and threads ----------


def test_normal_post_is_not_dropped():
    assert post_drop_reason(post()) is None


def test_self_promo_post_is_dropped():
    assert post_drop_reason(post(flair="I Made This :snoo_wink:")) == "self_promo"


def test_bot_megathread_post_is_not_dropped():
    # AutoModerator posts weekly threads full of human comments
    weekly = post(title="Ask Experienced Devs Weekly Thread", author="AutoModerator")
    assert post_drop_reason(weekly) is None


def test_removed_post_is_not_dropped_up_front():
    # Its comments may still be good; the thread rule decides later
    assert post_drop_reason(post(selftext="[removed]")) is None


def test_clean_post_keeps_surviving_title_and_blanks_removed_body():
    # developersIndia style: title survives, body is gone
    cleaned = clean_post(post(title="Laid off. Fresher with 1.5 YOE", selftext="[removed]"))
    assert cleaned["title"] == "Laid off. Fresher with 1.5 YOE"
    assert cleaned["selftext"] == ""


@pytest.mark.parametrize(
    "title", ["[ Removed by moderator ]", "[ Removed by Reddit ]", "[deleted by user]"]
)
def test_clean_post_blanks_placeholder_titles(title):
    assert clean_post(post(title=title, selftext="[removed]"))["title"] == ""


def test_clean_post_keeps_real_bracket_titles():
    title = "[0 YoE] 1+ year job searching with no interviews"
    assert clean_post(post(title=title))["title"] == title


def test_clean_post_does_not_change_the_original():
    original = post(selftext="[removed]")
    clean_post(original)
    assert original["selftext"] == "[removed]"


def test_keep_thread_needs_surviving_comments():
    assert keep_thread(1, RULES)
    assert not keep_thread(0, RULES)
