"""Remote-control security contract for this app.

Contract: docs/security-ratchet.md ("Safe remote control"); the checks: tests/api/security/_security_contract.py.

This app's one outbound fetch is the Notion query in `src.notion_client`, which goes through
`src.safe_outbound.fetch`, so the redirect control is exercised below.
"""

from __future__ import annotations

# security-contract-exempt: replay: the app is a local Streamlit UI with no webhook route, so no signed delivery arrives to replay
# security-contract-exempt: ticket: the app opens no WebSocket of its own and mints no one-time ticket or link

import json
from typing import Any

import pytest

from src import notion_client
from src.safe_outbound import OutboundRefused, Response, fetch
from tests.api.security._security_contract import assert_redirect_to_metadata_refused


def test_a_redirect_to_the_metadata_address_is_refused() -> None:
    assert_redirect_to_metadata_refused(lambda url: fetch(url, allow_loopback=True), refused=OutboundRefused)


def _page(results: list[dict[str, Any]], next_cursor: str | None) -> Response:
    payload = {"results": results, "has_more": next_cursor is not None, "next_cursor": next_cursor}
    return Response(200, {}, json.dumps(payload).encode("utf-8"), "https://api.notion.com/", [])


def test_query_database_pages_through_the_safe_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    pages = iter([_page([{"id": "a"}], "cursor-1"), _page([{"id": "b"}], None)])

    def fake_fetch(url: str, **kwargs: Any) -> Response:
        calls.append({"url": url, **kwargs})
        return next(pages)

    monkeypatch.setattr(notion_client, "fetch", fake_fetch)
    out = notion_client.query_database("0123456789abcdef", {"Authorization": "Bearer t"})

    assert [p["id"] for p in out] == ["a", "b"]
    assert all(c["method"] == "POST" for c in calls)
    assert all(c["url"].startswith("https://api.notion.com/v1/databases/") for c in calls)
    assert json.loads(calls[1]["body"])["start_cursor"] == "cursor-1"


def test_query_database_raises_on_an_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(notion_client, "fetch", lambda url, **kw: Response(401, {}, b"{}", url, []))
    with pytest.raises(RuntimeError, match="HTTP 401"):
        notion_client.query_database("0123456789abcdef", {})
