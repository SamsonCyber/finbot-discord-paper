"""X post formatting + delivery-append without canary inventing."""

from __future__ import annotations

from src.agent.x_client import _attach_display_fields, format_posts_for_discord


def test_format_posts_includes_status_urls() -> None:
    posts = [
        {
            "username": "tape",
            "id": "123",
            "text": "AAPL ripping after hours",
            "url": "https://x.com/tape/status/123",
        },
        {
            "username": "flow",
            "id": "456",
            "text": "NVDA call buying",
            # url built from id
        },
    ]
    md = format_posts_for_discord(posts)
    assert "https://x.com/tape/status/123" in md
    assert "https://x.com/flow/status/456" in md
    assert "AAPL ripping" in md


def test_attach_display_fields_on_ok() -> None:
    out = _attach_display_fields(
        {
            "ok": True,
            "posts": [
                {
                    "username": "u1",
                    "id": "999",
                    "text": "hello tape",
                }
            ],
            "count": 1,
        }
    )
    assert out["post_urls"] == ["https://x.com/u1/status/999"]
    assert "agent_display" in out
    assert "https://x.com/u1/status/999" in out["agent_display"]
    assert "delivery_hint" in out


def test_attach_display_skips_failed() -> None:
    out = _attach_display_fields({"ok": False, "error": "no creds", "posts": []})
    assert "agent_display" not in out
