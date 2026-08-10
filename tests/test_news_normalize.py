"""yfinance news shape: nested content vs legacy flat rows."""

from __future__ import annotations

from src.analysis.toolkit import get_news, normalize_yfinance_news_item


def test_normalize_nested_content_shape():
    """Yahoo 2025+ shape: title/publisher/link live under content."""
    raw = {
        "id": "abc",
        "content": {
            "title": "QuantumScape pivots to licensing",
            "summary": "Q2 update delayed commercialization.",
            "pubDate": "2026-08-09T03:21:48Z",
            "contentType": "STORY",
            "provider": {"displayName": "Simply Wall St."},
            "clickThroughUrl": {
                "url": "https://finance.yahoo.com/example",
            },
        },
    }
    row = normalize_yfinance_news_item(raw)
    assert row is not None
    assert row["title"].startswith("QuantumScape")
    assert row["publisher"] == "Simply Wall St."
    assert "yahoo.com" in row["link"]
    assert "2026-08-09" in row["published"]
    assert "licensing" in row["summary"].lower() or row["summary"]


def test_normalize_legacy_flat_shape():
    raw = {
        "title": "Old shape headline",
        "publisher": "Reuters",
        "link": "https://example.com/a",
        "providerPublishTime": 1_700_000_000,
        "type": "STORY",
    }
    row = normalize_yfinance_news_item(raw)
    assert row is not None
    assert row["title"] == "Old shape headline"
    assert row["publisher"] == "Reuters"
    assert row["link"] == "https://example.com/a"
    assert row["published"]  # timestamp formatted


def test_normalize_empty_title_skipped():
    assert normalize_yfinance_news_item({"content": {"title": ""}}) is None
    assert normalize_yfinance_news_item({"title": ""}) is None
    assert normalize_yfinance_news_item("nope") is None


def test_get_news_does_not_emit_blank_rows(monkeypatch):
    """Shipped get_news path: nested Yahoo rows become non-empty titles."""
    nested = [
        {
            "id": "1",
            "content": {
                "title": "Headline A",
                "provider": {"displayName": "Pub A"},
                "canonicalUrl": {"url": "https://ex.com/a"},
                "pubDate": "2026-08-01T12:00:00Z",
            },
        },
        {
            "id": "2",
            "content": {
                "title": "",  # drop
            },
        },
        {
            "title": "Legacy B",
            "publisher": "Pub B",
            "link": "https://ex.com/b",
            "providerPublishTime": 1_700_000_000,
        },
    ]

    class _T:
        news = nested

    import src.analysis.news as news_mod

    monkeypatch.setattr(news_mod, "yf", type("Y", (), {"Ticker": lambda *a, **k: _T()})())
    monkeypatch.setattr(news_mod, "_require_yfinance", lambda: None)

    out = get_news("QS", max_items=8)
    assert out["news_count"] == 2
    titles = [a["title"] for a in out["articles"]]
    assert titles == ["Headline A", "Legacy B"]
    assert all(a["title"] for a in out["articles"])


def test_registry_get_news_call_path(monkeypatch):
    """Real ToolRegistry.call('get_news') unwraps to articles with titles."""
    from src.agent.tools.registry import ToolRegistry

    nested = [
        {
            "content": {
                "title": "Registry path headline",
                "provider": {"displayName": "Wire"},
                "canonicalUrl": {"url": "https://ex.com/r"},
            }
        }
    ]

    class _T:
        news = nested

    import src.analysis.news as news_mod

    monkeypatch.setattr(news_mod, "yf", type("Y", (), {"Ticker": lambda *a, **k: _T()})())
    monkeypatch.setattr(news_mod, "_require_yfinance", lambda: None)

    tr = ToolRegistry()
    out = tr.call("get_news", {"ticker": "ONDS", "max_items": 5}, is_owner=True)
    assert isinstance(out, dict)
    assert out.get("tool") == "get_news" or "value" in out
    val = out.get("value") if isinstance(out.get("value"), dict) else out
    assert isinstance(val, dict)
    assert int(val.get("news_count") or 0) >= 1
    arts = val.get("articles") or []
    assert arts and arts[0].get("title") == "Registry path headline"
