from reddit_rag.ingest.clean import Rules
from reddit_rag.ingest.download import write_jsonl_zst
from reddit_rag.ingest.threads import (
    build_threads,
    nearest_kept_ancestor,
    read_subreddit,
    strip_prefix,
)

RULES = Rules(min_comment_score=2, long_comment_chars=100, min_thread_comments=1)


def post(id, title="A question", selftext="Details", flair=None):
    return {
        "id": id, "title": title, "selftext": selftext, "link_flair_text": flair,
        "author": "op", "distinguished": None, "score": 10, "created_utc": 100,
    }  # fmt: skip


def comment(id, post_id, parent=None, body="A good answer", score=5, at=200, author="user"):
    """parent=None means a top-level reply to the post."""
    return {
        "id": id,
        "link_id": f"t3_{post_id}",
        "parent_id": f"t1_{parent}" if parent else f"t3_{post_id}",
        "body": body, "score": score, "created_utc": at,
        "author": author, "distinguished": None,
    }  # fmt: skip


def parents(thread):
    return {c["id"]: c["parent_comment_id"] for c in thread.comments}


def test_strip_prefix():
    assert strip_prefix("t3_abc") == "abc"
    assert strip_prefix("t1_x_y") == "x_y"  # only the first underscore


def test_comments_grouped_under_their_post_oldest_first():
    threads, _ = build_threads(
        [post("p1"), post("p2")],
        [comment("b", "p1", at=300), comment("a", "p1", at=200), comment("c", "p2")],
        RULES,
    )
    assert [t.post["id"] for t in threads] == ["p1", "p2"]
    assert [c["id"] for c in threads[0].comments] == ["a", "b"]
    assert [c["id"] for c in threads[1].comments] == ["c"]


def test_reply_chain_is_linked():
    threads, _ = build_threads(
        [post("p")], [comment("a", "p"), comment("b", "p", parent="a")], RULES
    )
    assert parents(threads[0]) == {"a": None, "b": "a"}


def test_orphan_moves_up_to_nearest_kept_ancestor():
    # a -> b (removed) -> c   =>   c now replies to a
    threads, stats = build_threads(
        [post("p")],
        [
            comment("a", "p"),
            comment("b", "p", parent="a", body="[removed]"),
            comment("c", "p", parent="b"),
        ],
        RULES,
    )
    assert parents(threads[0]) == {"a": None, "c": "a"}
    assert stats["comment_reparented"] == 1


def test_orphan_goes_to_post_when_whole_chain_dropped():
    # a (bot) -> b (low quality) -> c   =>   c replies to the post
    threads, _ = build_threads(
        [post("p")],
        [
            comment("a", "p", author="AutoModerator"),
            comment("b", "p", parent="a", body="lol", score=1),
            comment("c", "p", parent="b"),
        ],
        RULES,
    )
    assert parents(threads[0]) == {"c": None}


def test_parent_never_downloaded_goes_to_post():
    threads, _ = build_threads([post("p")], [comment("c", "p", parent="unknown")], RULES)
    assert parents(threads[0]) == {"c": None}


def test_nearest_kept_ancestor_survives_a_loop():
    parent_of = {"a": "b", "b": "a"}  # corrupt data
    assert nearest_kept_ancestor("a", parent_of, kept={}) is None


def test_comment_under_dropped_or_missing_post_is_dropped():
    threads, stats = build_threads(
        [post("promo", flair="I Made This :snoo_wink:")],
        [comment("a", "promo"), comment("b", "not_downloaded")],
        RULES,
    )
    assert threads == []
    assert stats["post_dropped_self_promo"] == 1
    assert stats["comment_dropped_no_post"] == 2


def test_thread_with_no_surviving_comments_is_dropped():
    threads, stats = build_threads([post("p")], [comment("a", "p", body="[deleted]")], RULES)
    assert threads == []
    assert stats["thread_dropped_too_few_comments"] == 1


def test_removed_post_with_good_comments_is_kept_with_blank_text():
    threads, _ = build_threads(
        [post("p", title="[ Removed by moderator ]", selftext="[removed]")],
        [comment("a", "p")],
        RULES,
    )
    assert threads[0].post["title"] == ""
    assert threads[0].post["selftext"] == ""
    assert len(threads[0].comments) == 1


def test_min_thread_comments_drops_small_threads_and_counts_their_comments():
    rules = Rules(min_comment_score=2, long_comment_chars=100, min_thread_comments=2)
    threads, stats = build_threads([post("p")], [comment("a", "p")], rules)
    assert threads == []
    assert stats["comment_dropped_thread_dropped"] == 1


def test_stats_add_up():
    _, stats = build_threads(
        [post("p"), post("promo", flair="I Made This")],
        [
            comment("a", "p"),
            comment("b", "p", body="[removed]"),
            comment("c", "p", author="AutoModerator"),
            comment("d", "p", body="+1", score=1),
            comment("e", "promo"),
        ],
        RULES,
    )
    dropped = sum(v for k, v in stats.items() if k.startswith("comment_dropped_"))
    assert stats["comment_read"] == 5
    assert stats["comment_kept"] + dropped == stats["comment_read"]


def test_cross_month_comment_finds_its_post(tmp_path):
    # Post from September, comment on it from October
    write_jsonl_zst(tmp_path / "raw/sub/posts/2026-09.jsonl.zst", iter([post("p")]))
    write_jsonl_zst(tmp_path / "raw/sub/posts/2026-10.jsonl.zst", iter([]))
    write_jsonl_zst(tmp_path / "raw/sub/comments/2026-10.jsonl.zst", iter([comment("a", "p")]))

    threads, _ = build_threads(
        read_subreddit(tmp_path, "Sub", "posts"),  # name is lower-cased like the downloader
        read_subreddit(tmp_path, "Sub", "comments"),
        RULES,
    )
    assert [c["id"] for c in threads[0].comments] == ["a"]


def test_read_subreddit_skips_unfinished_downloads(tmp_path):
    folder = tmp_path / "raw/sub/posts"
    write_jsonl_zst(folder / "2026-09.jsonl.zst", iter([post("p")]))
    (folder / "2026-10.jsonl.zst.tmp").write_bytes(b"half written")
    assert [p["id"] for p in read_subreddit(tmp_path, "sub", "posts")] == ["p"]
