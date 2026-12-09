"""Download posts and comments for one subreddit from the Arctic Shift API.

One file per (subreddit, kind, month):
    data/raw/<subreddit>/posts/2026-10.jsonl.zst
    data/raw/<subreddit>/comments/2026-10.jsonl.zst

Each line in a file is one post or comment as JSON. Files are zstd-compressed.

Usage:
    uv run python -m reddit_rag.ingest.download developersIndia --from 2026-10 --to 2026-10

Why the API and not the monthly dumps: a dump holds ALL of Reddit for a month
(~80 GB compressed), and it is sorted by time, so getting one subreddit still means
downloading the whole thing. The API pages through just one subreddit.
"""

import argparse
import io
import json
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import httpx
import zstandard

BASE_URL = "https://arctic-shift.photon-reddit.com"
PAGE_SIZE = 100  # the API's maximum fixed page size
MAX_RETRIES = 15  # 2+4+8+16+32 then 60s each: ~10 minutes of patience in total
FIRST_RETRY_WAIT = 2  # seconds; doubles on each retry: 2, 4, 8, 16...
MAX_RETRY_WAIT = 60  # never wait longer than this for a single retry

# Only ask for the fields we use. Smaller responses, less load on the server.
# `author` is only used to drop bots during cleaning; it is never stored in Postgres.
FIELDS = {
    "posts": [
        "id", "subreddit", "author", "title", "selftext", "link_flair_text",
        "score", "num_comments", "created_utc", "distinguished", "over_18",
    ],
    "comments": [
        "id", "subreddit", "author", "body", "link_id", "parent_id",
        "score", "created_utc", "distinguished",
    ],
}  # fmt: skip

Kind = str  # "posts" or "comments"


# ---------- Months ----------


def parse_month(text: str) -> tuple[int, int]:
    """'2026-10' -> (2026, 10)"""
    year, month = text.split("-")
    return int(year), int(month)


def months_between(start: str, end: str) -> list[str]:
    """All months from start to end, inclusive: ('2026-11', '2027-01') -> 3 months."""
    year, month = parse_month(start)
    end_year, end_month = parse_month(end)
    months = []
    while (year, month) <= (end_year, end_month):
        months.append(f"{year:04d}-{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def month_bounds(month: str) -> tuple[int, int]:
    """Unix seconds for the start of this month and the start of the next one."""
    year, mon = parse_month(month)
    start = datetime(year, mon, 1, tzinfo=UTC)
    end = (
        datetime(year + 1, 1, 1, tzinfo=UTC)
        if mon == 12
        else datetime(year, mon + 1, 1, tzinfo=UTC)
    )
    return int(start.timestamp()), int(end.timestamp())


def output_path(data_dir: Path, subreddit: str, kind: Kind, month: str) -> Path:
    return data_dir / "raw" / subreddit.lower() / kind / f"{month}.jsonl.zst"


# ---------- API ----------


class ArcticShiftError(Exception):
    pass


def fetch_page(
    client: httpx.Client, kind: Kind, subreddit: str, after: int, before: int
) -> list[dict]:
    """One page (up to 100 items), oldest first, created in [after, before).

    Retries when the server says to slow down (HTTP 429, or 422 "Timeout") or the
    connection fails. See retry_wait for how long it waits.
    """
    params = {
        "subreddit": subreddit,
        "after": after,
        "before": before,
        "sort": "asc",
        "limit": PAGE_SIZE,
        "fields": ",".join(FIELDS[kind]),
    }
    for attempt in range(1, MAX_RETRIES + 1):
        reset = None
        try:
            response = client.get(f"/api/{kind}/search", params=params)
            body = response.json()
            if response.status_code == 200 and body.get("data") is not None:
                return body["data"]
            error = body.get("error") or f"HTTP {response.status_code}"
            reset = response.headers.get("x-ratelimit-reset")
        except (httpx.TransportError, ValueError) as e:  # network trouble, or not JSON
            error = f"{type(e).__name__}: {e}"

        if attempt == MAX_RETRIES:
            raise ArcticShiftError(f"{kind} after={after}: {error} (gave up after {attempt} tries)")
        wait = retry_wait(attempt, reset)
        print(
            f"  server says: {error!r}. Waiting {wait}s (try {attempt}/{MAX_RETRIES})", flush=True
        )
        time.sleep(wait)
    raise AssertionError("unreachable")


def retry_wait(attempt: int, reset: str | None) -> int:
    """Seconds to wait before retry number `attempt`.

    Starts short and doubles (2, 4, 8...). The "slow down" errors usually clear in
    a couple of seconds, so waiting out the full rate-limit reset (often ~50s)
    every time made downloads ~10x slower. The server's reset time is still the
    upper bound: there's no point waiting longer than that.
    """
    wait = min(FIRST_RETRY_WAIT * 2 ** (attempt - 1), MAX_RETRY_WAIT)
    if reset is not None and reset.isdigit():
        wait = min(wait, int(reset) + 1)
    return wait


FetchPage = Callable[[int, int], list[dict]]


def iter_month(fetch: FetchPage, start: int, end: int) -> Iterator[dict]:
    """Yield every item created in [start, end), oldest first, each exactly once.

    Paging: after each page, ask again starting from the last item's timestamp.
    We start 1 second *before* it, so items sharing that exact second can't be
    skipped, then drop anything we've already yielded.
    """
    cursor = start
    seen_ids: set[str] = set()
    while True:
        page = fetch(cursor, end)
        new = [item for item in page if item["id"] not in seen_ids]
        for item in new:
            seen_ids.add(item["id"])
            yield item
        if len(page) < PAGE_SIZE or not new:
            return  # last page
        cursor = max(start, int(page[-1]["created_utc"]) - 1)


# ---------- Files ----------


def write_jsonl_zst(path: Path, items: Iterator[dict]) -> int:
    """Write items to a compressed file. Returns the count.

    Writes to a temp file first and renames at the end, so an interrupted
    download never leaves a half-written file that looks finished.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with open(tmp, "wb") as raw, zstandard.ZstdCompressor(level=10).stream_writer(raw) as zst:
        text = io.TextIOWrapper(zst, encoding="utf-8")
        for item in items:
            text.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
        text.flush()
    tmp.rename(path)
    return count


def read_jsonl_zst(path: Path) -> Iterator[dict]:
    """Read back a file written by write_jsonl_zst, one item at a time."""
    with open(path, "rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as zst:
        for line in io.TextIOWrapper(zst, encoding="utf-8"):
            yield json.loads(line)


# ---------- Main ----------


def download(subreddit: str, months: list[str], kinds: list[Kind], data_dir: Path) -> None:
    with httpx.Client(base_url=BASE_URL, timeout=90) as client:
        for month in months:
            start, end = month_bounds(month)
            for kind in kinds:
                path = output_path(data_dir, subreddit, kind, month)
                if path.exists():
                    print(f"skip  {path} (already downloaded)", flush=True)
                    continue

                def fetch(after: int, before: int, kind: Kind = kind) -> list[dict]:
                    return fetch_page(client, kind, subreddit, after, before)

                began = time.monotonic()
                count = write_jsonl_zst(path, iter_month(fetch, start, end))
                took = time.monotonic() - began
                print(f"saved {path}: {count} {kind} in {took:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("subreddit")
    parser.add_argument("--from", dest="start", required=True, help="first month, e.g. 2026-10")
    parser.add_argument("--to", dest="end", required=True, help="last month, e.g. 2026-11")
    parser.add_argument("--kind", choices=["posts", "comments"], action="append")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    download(
        args.subreddit,
        months_between(args.start, args.end),
        args.kind or ["posts", "comments"],
        args.data_dir,
    )


if __name__ == "__main__":
    main()
