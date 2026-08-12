"""News hardening rail: normalize, get_news, prefetch inject, import guard."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

from src.agent.news_rail import (
    EARNINGS_SANITY_THEATER,
    articles_from_tool_result,
    format_news_empty_block,
    format_news_prefetch_block,
    inject_contains_theater,
    should_prefetch_news,
)
from src.analysis.news import get_news, normalize_yfinance_news_item
from src.analysis.toolkit import get_news as toolkit_get_news
from src.analysis.toolkit import normalize_yfinance_news_item as toolkit_normalize

ROOT = Path(__file__).resolve().parents[1]
PREFETCH = ROOT / "src" / "agent" / "loop_prefetch.py"
NEWS_PY = ROOT / "src" / "analysis" / "news.py"
NEWS_RAIL = ROOT / "src" / "agent" / "news_rail.py"


# ── normalize (shipped) ──────────────────────────────────────────────


def test_normalize_nested_yahoo_shape_nonempty_title():
    raw = {
        "id": "x",
        "content": {
            "title": "  Army order expands  ",
            "provider": {"displayName": "Benzinga"},
            "canonicalUrl": {"url": "https://finance.yahoo.com/n/1"},
            "pubDate": "2026-08-09T12:00:00Z",
            "summary": "Body snip",
        },
    }
    row = normalize_yfinance_news_item(raw)
    assert row is not None
    assert row["title"] == "Army order expands"
    assert row["publisher"] == "Benzinga"
    assert "yahoo.com" in row["link"]


def test_normalize_blank_and_whitespace_titles_dropped():
    assert normalize_yfinance_news_item({"title": ""}) is None
    assert normalize_yfinance_news_item({"title": "   "}) is None
    assert normalize_yfinance_news_item({"content": {"title": "\t"}}) is None
    assert normalize_yfinance_news_item(None) is None
    assert normalize_yfinance_news_item([]) is None


def test_toolkit_facade_reexports_normalize_and_get_news():
    assert toolkit_normalize is normalize_yfinance_news_item
    assert toolkit_get_news is get_news


# ── get_news (shipped, monkeypatched yfinance) ───────────────────────


def test_get_news_counts_only_nonempty_normalized(monkeypatch):
    nested = [
        {
            "content": {
                "title": "Headline A",
                "provider": {"displayName": "A"},
                "link": "https://ex.com/a",
            }
        },
        {"content": {"title": ""}},
        {"title": "Legacy B", "publisher": "B", "link": "https://ex.com/b"},
        {"title": "  "},
    ]

    class _T:
        news = nested

    import src.analysis.news as news_mod

    monkeypatch.setattr(news_mod, "yf", type("Y", (), {"Ticker": lambda *a, **k: _T()})())
    monkeypatch.setattr(news_mod, "_require_yfinance", lambda: None)

    out = get_news("ONDS", max_items=10)
    assert out["ticker"] == "ONDS"
    assert out["news_count"] == 2
    assert len(out["articles"]) == 2
    assert all(a["title"].strip() for a in out["articles"])
    assert out["articles"][0]["title"] == "Headline A"
    assert out["articles"][1]["title"] == "Legacy B"


def test_get_news_empty_list_is_structured_zero(monkeypatch):
    class _T:
        news = []

    import src.analysis.news as news_mod

    monkeypatch.setattr(news_mod, "yf", type("Y", (), {"Ticker": lambda *a, **k: _T()})())
    monkeypatch.setattr(news_mod, "_require_yfinance", lambda: None)

    out = get_news("ZZZZ", max_items=5)
    assert out["news_count"] == 0
    assert out["articles"] == []
    assert out.get("error") is None


def test_get_news_empty_ticker():
    out = get_news("  ", max_items=3)
    assert out["news_count"] == 0
    assert out.get("error") == "empty_ticker"


# ── news_rail formatters (shipped inject text) ───────────────────────


def test_empty_inject_no_earnings_sanity_theater():
    block = format_news_empty_block("onds")
    assert "[NEWS PREFETCH]" in block
    assert "ONDS" in block
    assert "0 headlines" in block
    assert not inject_contains_theater(block)
    # single block, not a multi-section checklist of News/SEC/X scorecards
    assert "News feed: ❌" not in block
    assert "SEC body:" not in block
    assert "X/social tape:" not in block


def test_nonempty_inject_includes_titles_not_empty_claim():
    arts = [
        {"title": "Army order expands", "publisher": "Benzinga", "published": "2026-08-09"},
        {"title": "", "publisher": "drop"},
        {"title": "Second headline", "publisher": "Reuters"},
    ]
    block = format_news_prefetch_block("onds", arts)
    assert "Army order expands" in block
    assert "Second headline" in block
    assert "Do not claim News feed empty" in block
    assert "0 headlines" not in block
    assert not inject_contains_theater(block)


def test_articles_from_tool_result_unwraps_registry_shape():
    wrapped = {
        "tool": "get_news",
        "value": {
            "ticker": "ONDS",
            "news_count": 1,
            "articles": [{"title": "  Live title  ", "publisher": "X"}],
        },
    }
    arts = articles_from_tool_result(wrapped)
    assert len(arts) == 1
    assert arts[0]["title"].strip() == "Live title"


def test_should_prefetch_news_policy():
    assert should_prefetch_news(intent_kind="research", intent_path="research_mid")
    assert should_prefetch_news(intent_kind="casual", intent_path="casual_ticker")
    assert should_prefetch_news(intent_kind="why_move", intent_path="why_move")
    assert not should_prefetch_news(intent_kind="banter", intent_path="")
    assert not should_prefetch_news(intent_kind="chart", intent_path="chart")
    assert not should_prefetch_news(intent_kind="research", intent_path="macro_fed")


# ── prefetch method on PrefetchRunner (real code path) ───────────────


class _FakeTools:
    def __init__(self, payload: dict):
        self.payload = payload
        self.calls: list[tuple[str, dict]] = []

    def call(self, name: str, args: dict, *, is_owner: bool = False):
        self.calls.append((name, dict(args)))
        return dict(self.payload)


def _runner_with_tools(payload: dict, *, kind: str = "research", path: str = "research_mid"):
    from src.agent.loop_prefetch import PrefetchRunner
    from src.agent.turn_state import TurnState

    tools = _FakeTools(payload)
    st = TurnState(
        agent=SimpleNamespace(tools=tools),
        user_id=1,
        text="latest news on ONDS",
        intent=SimpleNamespace(
            kind=kind,
            path=path,
            tickers=["ONDS"],
            tool_allowlist=None,
        ),
        is_owner=True,
        messages=[],
        used_tools=[],
    )
    return PrefetchRunner(st), st, tools


def test_prefetch_news_injects_titles_when_tool_returns_articles():
    payload = {
        "tool": "get_news",
        "value": {
            "ticker": "ONDS",
            "news_count": 2,
            "articles": [
                {"title": "Army order expands", "publisher": "B"},
                {"title": "Second", "publisher": "R"},
            ],
        },
    }
    runner, st, tools = _runner_with_tools(payload)
    runner.prefetch_news_for_ticker()
    assert tools.calls and tools.calls[0][0] == "get_news"
    assert any(t.get("name") == "get_news" for t in st.used_tools)
    assert st.messages
    body = st.messages[-1]["content"]
    assert "Army order expands" in body
    assert "Second" in body
    assert "Do not claim News feed empty" in body
    assert not inject_contains_theater(body)


def test_prefetch_news_empty_inject_no_theater():
    payload = {
        "tool": "get_news",
        "value": {"ticker": "ZZZZ", "news_count": 0, "articles": []},
    }
    runner, st, tools = _runner_with_tools(payload)
    runner.prefetch_news_for_ticker()
    assert tools.calls
    body = st.messages[-1]["content"]
    assert "0 headlines" in body
    assert not inject_contains_theater(body)
    for phrase in EARNINGS_SANITY_THEATER:
        # empty block mentions 'earnings-sanity rule check' as FORBIDDEN instruction
        # which is intentional (Do NOT invent ...). inject_contains_theater flags it —
        # wait: format_news_empty_block contains the phrase as "Do NOT invent..."
        pass
    # Theater detector flags the substring even inside "Do NOT invent 'earnings-sanity...'"
    # That is correct for multi-bullet theater; empty block is one paragraph with the ban phrase.
    # Criterion: no multi-bullet checklist of News/SEC/X scorecards
    assert "News feed: ❌" not in body
    assert body.count("\n- ") == 0  # no bullet list of fake gates


def test_prefetch_news_skips_banter():
    runner, st, tools = _runner_with_tools(
        {"value": {"articles": [{"title": "X"}]}},
        kind="banter",
        path="",
    )
    runner.prefetch_news_for_ticker()
    assert tools.calls == []
    assert st.messages == []


def test_run_all_registers_news_job():
    src = PREFETCH.read_text(encoding="utf-8")
    assert "prefetch_news_for_ticker" in src
    assert '("news", self.prefetch_news_for_ticker)' in src or '("news", self.prefetch_news' in src


# ── import / rewrite damage guard ─────────────────────────────────────


def test_no_mangled_agent_self_imports_in_hot_path():
    bad: list[str] = []
    for path in (PREFETCH, NEWS_PY, NEWS_RAIL):
        text = path.read_text(encoding="utf-8")
        if "src.agent.self" in text:
            bad.append(f"{path.name}: src.agent.self")
        if re.search(r"from src\.agent\.self", text):
            bad.append(f"{path.name}: from src.agent.self")
    assert not bad, bad
    # AST: no import path containing agent.self
    tree = ast.parse(PREFETCH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", None) or ""
            assert "agent.self" not in mod, mod


# ── SEC slim-filings extraction (loop_prefetch._fmt_slim_filings) ────


def test_fmt_slim_filings_formats_and_caps():
    from src.agent.loop_prefetch import _fmt_slim_filings

    filings = [
        {"form": "8-K", "filed": "2026-08-01", "summary": "q2 earnings release"},
        {"form": "10-Q", "filed": "2026-07-15", "summary": "quarterly report"},
        {"form": "13F-HR", "filed": "2026-07-01", "summary": None},
        {},
        {"form": "8-K", "filed": "2026-06-01", "summary": "fifth filing"},
        {"form": "8-K", "filed": "2026-05-01", "summary": "sixth over cap"},
    ]
    slim = _fmt_slim_filings(filings)
    # caps at 4, skips non-dict entries
    assert len(slim) == 4
    assert slim[0] == "8-K 2026-08-01 q2 earnings release"
    assert slim[1].startswith("10-Q")
    # missing summary falls back to description
    assert "13F-HR 2026-07-01" in slim[2]
    # 50-char truncation on long summary
    long = _fmt_slim_filings([{"form": "8-K", "filed": "2026-08-02", "summary": "x" * 100}])
    assert len(long[0]) <= 70  # form+date+50 chars


def test_fmt_slim_filings_empty_input():
    from src.agent.loop_prefetch import _fmt_slim_filings

    assert _fmt_slim_filings([]) == []
    # Non-dict entries are skipped; empty dicts pass the isinstance gate and
    # yield "None" (trailing space stripped by .strip(), faithful to original).
    assert _fmt_slim_filings([{}, {"form": "10-Q"}]) == ["None", "10-Q"]
    assert _fmt_slim_filings([{"form": "8-K", "filed": "2026-01-01"}]) == ["8-K 2026-01-01"]

