"""get_news must parse nested yfinance content.* (not empty titles)."""

from __future__ import annotations

from src.analysis.toolkit import get_news, normalize_yfinance_news_item

# Historical test name; implementation is normalize_yfinance_news_item.
parse_yfinance_news_article = normalize_yfinance_news_item


def test_parse_nested_yfinance_content():
    raw = {
        "id": "abc",
        "content": {
            "title": "NVDA beats on data center",
            "summary": "Street reacts.",
            "pubDate": "2026-08-09T12:30:00Z",
            "contentType": "STORY",
            "provider": {"displayName": "Yahoo Finance"},
            "canonicalUrl": {
                "url": "https://finance.yahoo.com/news/nvda-beats.html"
            },
        },
    }
    p = parse_yfinance_news_article(raw)
    assert p is not None
    assert p["title"] == "NVDA beats on data center"
    assert p["publisher"] == "Yahoo Finance"
    assert "yahoo.com" in p["link"]
    assert p["published"].startswith("2026-08-09")


def test_parse_legacy_flat():
    raw = {
        "title": "AAPL launches something",
        "publisher": "Reuters",
        "link": "https://example.com/a",
        "providerPublishTime": 1_723_000_000,
        "type": "STORY",
    }
    p = parse_yfinance_news_article(raw)
    assert p is not None
    assert p["title"].startswith("AAPL")
    assert p["publisher"] == "Reuters"
    assert p["link"].startswith("http")


def test_parse_skips_empty():
    assert parse_yfinance_news_article({}) is None
    assert parse_yfinance_news_article({"content": {}}) is None
    assert parse_yfinance_news_article({"title": ""}) is None


def test_get_news_uses_nested_shape(monkeypatch):
    nested = [
        {
            "id": "1",
            "content": {
                "title": "Headline one about NVDA",
                "summary": "s1",
                "pubDate": "2026-08-09T10:00:00Z",
                "provider": {"displayName": "Yahoo Finance"},
                "clickThroughUrl": {"url": "https://example.com/1"},
            },
        },
        {
            "id": "2",
            "content": {
                "title": "Headline two about NVDA",
                "summary": "s2",
                "pubDate": "2026-08-09T11:00:00Z",
                "provider": {"displayName": "Benzinga"},
                "canonicalUrl": {"url": "https://example.com/2"},
            },
        },
    ]

    class _FakeTicker:
        def __init__(self, _t):
            self.news = nested

    import src.analysis.news as news_mod

    monkeypatch.setattr(
        news_mod, "yf", type("Y", (), {"Ticker": staticmethod(lambda t: _FakeTicker(t))})()
    )

    out = get_news("NVDA", max_items=5)
    assert out["news_count"] >= 2
    assert out.get("source") == "yfinance"
    assert out.get("error") is None
    titles = [a["title"] for a in out["articles"]]
    assert "Headline one about NVDA" in titles
    assert all(a["title"] for a in out["articles"])


def test_get_news_empty_titles_yield_zero_count(monkeypatch):
    """Blank titles never count as usable news (normalize drops them)."""

    class _FakeTicker:
        def __init__(self, _t):
            # Nested missing titles → parse fails
            self.news = [{"id": "x", "content": {"title": ""}}]

    import src.analysis.news as news_mod

    monkeypatch.setattr(
        news_mod, "yf", type("Y", (), {"Ticker": staticmethod(lambda t: _FakeTicker(t))})()
    )

    out = get_news("TSLA", max_items=5)
    assert out["news_count"] == 0
    assert out["articles"] == []
    assert out["source"] == "yfinance"
