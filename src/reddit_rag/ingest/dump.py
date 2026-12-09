"""Turn lines from a monthly Reddit dump into our raw file format.

The monthly dumps (Academic Torrents, "Reddit comments/submissions YYYY-MM") hold
ALL of Reddit for a month: ~55-80 GB compressed, ~10x that decompressed. This is
the fallback when the Arctic Shift API is too slow (see docs/data-notes.md).

The heavy lifting is done by fast command-line tools; this script only handles
the few lines that survive. Feed it with a pipeline like:

    unzip -p reddit.zip reddit/comments/RC_2026-09.zst \\
      | zstd -dc --long=31 \\
      | grep -F '"subreddit":"cscareerquestions"' \\
      | uv run python -m reddit_rag.ingest.dump cscareerquestions --kind comments --month 2026-09

- `--long=31`: the dumps were compressed with a 2 GB window; zstd refuses without it.
- `grep -F`: a quick text pre-filter. It also lets through crossposts and quotes
  that merely *mention* the subreddit, so we re-check the real field here.

Output is the same file the API downloader writes:
    data/raw/<subreddit>/<kind>/<month>.jsonl.zst
with the same fields, so nothing downstream can tell the difference.
"""

import argparse
import json
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

from reddit_rag.ingest.download import FIELDS, Kind, month_bounds, output_path, write_jsonl_zst


def select(
    lines: Iterable[str], subreddit: str, kind: Kind, month: str, stats: dict[str, int]
) -> Iterator[dict]:
    """Yield items that really belong to this subreddit and month, trimmed to our fields."""
    start, end = month_bounds(month)
    wanted = subreddit.lower()
    for line in lines:
        if not line.strip():
            continue
        stats["read"] += 1
        item = json.loads(line)
        if (item.get("subreddit") or "").lower() != wanted:
            stats["other_subreddit"] += 1  # e.g. a crosspost that mentions it
            continue
        if not start <= int(item["created_utc"]) < end:
            stats["other_month"] += 1
            continue
        stats["kept"] += 1
        yield {field: item.get(field) for field in FIELDS[kind]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter dump lines from stdin into our format.")
    parser.add_argument("subreddit")
    parser.add_argument("--kind", choices=["posts", "comments"], required=True)
    parser.add_argument("--month", required=True, help="e.g. 2026-09")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    path = output_path(args.data_dir, args.subreddit, args.kind, args.month)
    if path.exists():
        sys.exit(f"{path} already exists; delete it first if you want to replace it")

    stats = {"read": 0, "other_subreddit": 0, "other_month": 0, "kept": 0}
    count = write_jsonl_zst(path, select(sys.stdin, args.subreddit, args.kind, args.month, stats))
    print(f"saved {path}: {count} {args.kind} | {stats}", flush=True)


if __name__ == "__main__":
    main()
