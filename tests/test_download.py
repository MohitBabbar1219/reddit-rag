"""Tests for the Arctic Shift downloader. No network: the API is faked."""

import httpx
import pytest

from reddit_rag.ingest import download as dl
from reddit_rag.ingest.download import (
    ArcticShiftError,
    fetch_page,
    iter_month,
    month_bounds,
    months_between,
    output_path,
    read_jsonl_zst,
    write_jsonl_zst,
)

# ---------- Months ----------


def test_months_between_crosses_year_end():
    assert months_between("2026-11", "2027-02") == ["2026-11", "2026-12", "2027-01", "2027-02"]


def test_months_between_single_month():
    assert months_between("2026-10", "2026-10") == ["2026-10"]


def test_month_bounds():
    start, end = month_bounds("2026-12")
    assert start == 1796083200  # 2026-12-01 00:00 UTC
    assert end == 1798761600  # 2027-01-01 00:00 UTC


def test_output_path_lowercases_subreddit(tmp_path):
    path = output_path(tmp_path, "developersIndia", "posts", "2026-10")
    assert path == tmp_path / "raw" / "developersindia" / "posts" / "2026-10.jsonl.zst"


# ---------- Paging ----------


def fake_api(items):
    """A fake fetch(after, before) over a list of items, like the real API:
    items with after <= created_utc < before, oldest first, max one page."""
    calls = []

    def fetch(after, before):
        calls.append(after)
        matching = [i for i in items if after <= i["created_utc"] < before]
        return matching[: dl.PAGE_SIZE]

    return fetch, calls


def make_items(timestamps):
    return [{"id": f"id{n}", "created_utc": ts} for n, ts in enumerate(timestamps)]


def test_single_short_page():
    items = make_items([10, 20, 30])
    fetch, calls = fake_api(items)
    assert list(iter_month(fetch, 0, 100)) == items
    assert len(calls) == 1


def test_many_pages_return_everything_once():
    items = make_items(range(250))  # 2.5 pages
    fetch, calls = fake_api(items)
    result = list(iter_month(fetch, 0, 1000))
    assert [i["id"] for i in result] == [i["id"] for i in items]
    assert len(calls) == 3


def test_items_sharing_a_timestamp_across_pages_are_not_lost():
    # 99 items, then 5 items in the same second straddling the page boundary
    items = make_items(list(range(99)) + [500] * 5)
    fetch, _ = fake_api(items)
    result = list(iter_month(fetch, 0, 1000))
    assert len(result) == 104
    assert len({i["id"] for i in result}) == 104  # no duplicates


def test_only_items_inside_the_month():
    items = make_items([5, 50, 150])
    fetch, _ = fake_api(items)
    assert [i["created_utc"] for i in iter_month(fetch, 10, 100)] == [50]


# ---------- API errors and retries ----------


def client_with(responses):
    """httpx client whose requests get the given responses in order."""
    queue = list(responses)
    seen = []

    def handler(request):
        seen.append(request)
        return queue.pop(0)

    return httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)), seen


def test_fetch_page_sends_filters(monkeypatch):
    client, seen = client_with([httpx.Response(200, json={"data": [{"id": "a"}]})])
    assert fetch_page(client, "posts", "ExperiencedDevs", 100, 200) == [{"id": "a"}]

    params = seen[0].url.params
    assert seen[0].url.path == "/api/posts/search"
    assert params["subreddit"] == "ExperiencedDevs"
    assert params["after"] == "100"
    assert params["sort"] == "asc"
    assert "title" in params["fields"]


def test_fetch_page_waits_and_retries_when_told_to_slow_down(monkeypatch):
    waits = []
    monkeypatch.setattr(dl.time, "sleep", waits.append)
    slow_down = httpx.Response(
        422, json={"data": None, "error": "Timeout"}, headers={"x-ratelimit-reset": "7"}
    )
    ok = httpx.Response(200, json={"data": []})
    client, seen = client_with([slow_down, ok])

    assert fetch_page(client, "posts", "x", 0, 1) == []
    assert len(seen) == 2
    assert waits == [2]  # short first retry, not the full 7s reset


def test_retry_wait_doubles_and_is_capped():
    assert [dl.retry_wait(n, None) for n in range(1, 8)] == [2, 4, 8, 16, 32, 60, 60]


def test_retry_wait_never_exceeds_server_reset():
    assert dl.retry_wait(5, "9") == 10  # 32s would be pointless: limit resets in 9s
    assert dl.retry_wait(1, "9") == 2
    assert dl.retry_wait(3, "garbage") == 8


def test_fetch_page_retries_network_errors(monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ConnectError("connection reset")
        return httpx.Response(200, json={"data": [{"id": "a"}]})

    client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
    assert fetch_page(client, "posts", "x", 0, 1) == [{"id": "a"}]
    assert len(calls) == 2


def test_fetch_page_gives_up_eventually(monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    always_429 = [httpx.Response(429, json={"error": "rate limited"})] * dl.MAX_RETRIES
    client, _ = client_with(always_429)

    with pytest.raises(ArcticShiftError, match="gave up"):
        fetch_page(client, "posts", "x", 0, 1)


# ---------- Files ----------


def test_write_then_read_round_trip(tmp_path):
    items = [{"id": "a", "body": "Notice period 😅"}, {"id": "b", "body": "Hindi: नोटिस"}]
    path = tmp_path / "out" / "2026-10.jsonl.zst"

    assert write_jsonl_zst(path, iter(items)) == 2
    assert list(read_jsonl_zst(path)) == items
    assert not path.with_suffix(".zst.tmp").exists()


def test_interrupted_write_leaves_no_finished_file(tmp_path):
    path = tmp_path / "2026-10.jsonl.zst"

    def broken():
        yield {"id": "a"}
        raise ConnectionError("network dropped")

    with pytest.raises(ConnectionError):
        write_jsonl_zst(path, broken())
    assert not path.exists()  # so the next run downloads this month again
