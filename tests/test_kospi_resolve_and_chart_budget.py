"""KOSPI / index-alias resolve + chart TV budget so CASUAL cannot hang 180s.

Incident: "What about KOSPI" → bare KOSPI hit TV/yfinance unresolved, burned
the 180s CASUAL wall, user saw only the timeout embed.
"""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

import pytest

from src.agent.chart_tools import fetch_chart_sync
from src.agent.intent import CASUAL, classify_intent, timeout_for_text
from src.agent.safe_ticker import (
    INDEX_ALIASES,
    extract_tickers,
    resolve_data_symbol,
    safe_ticker,
)
from src.agent.tools import ToolRegistry
from src.analysis.chart_service import _request_tv_chart_sync

# ── intent / wall ─────────────────────────────────────────────────────


def test_what_about_kospi_is_casual_with_ticker_and_180_wall():
    text = "What about KOSPI"
    assert extract_tickers(text) == ["KOSPI"]
    intent = classify_intent(text)
    assert intent.kind == CASUAL
    assert intent.tickers == ["KOSPI"]
    assert timeout_for_text(text) == 180


def test_chart_keyword_wall_not_pinned_to_180():
    # Progressive walls: CHART is 300; agent config must not force 180 for all.
    assert timeout_for_text("chart AAPL daily") == 300
    assert timeout_for_text("chart KOSPI") == 300


# ── pure alias resolve ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("KOSPI", "^KS11"),
        ("kospi", "^KS11"),
        ("Kospi", "^KS11"),
        ("^KS11", "^KS11"),
        ("AAPL", "AAPL"),
        ("", ""),
        ("NIKKEI", "^N225"),
        ("SPX", "^GSPC"),
        ("VIX", "^VIX"),
    ],
)
def test_resolve_data_symbol_aliases(raw, expected):
    assert resolve_data_symbol(raw) == expected


def test_index_aliases_keys_are_safe_ticker_form():
    for k, v in INDEX_ALIASES.items():
        assert safe_ticker(k) == k
        assert safe_ticker(v) == v or v.startswith("^")


# ── tool path: _tk + resolve_company ──────────────────────────────────


def test_tk_and_resolve_company_map_kospi():
    reg = ToolRegistry()
    assert reg._tk("KOSPI") == "^KS11"
    assert reg._tk("kospi") == "^KS11"
    out = reg._resolve_company("KOSPI")
    assert out.get("error") is None
    val = out.get("value") or {}
    assert val.get("ticker") == "^KS11"


def test_get_ohlcv_via_registry_uses_resolved_symbol(monkeypatch):
    """Shipped tool path: bare KOSPI resolves to ^KS11 and returns live OHLCV."""
    # Bypass L2 cache so we always hit the live resolve → yfinance path.
    monkeypatch.setattr("src.agent.tool_cache.should_cache", lambda _name: False, raising=False)
    reg = ToolRegistry()
    # Prove _tk resolves before the toolkit call.
    assert reg._tk("KOSPI") == "^KS11"
    res = reg.call("get_ohlcv", {"ticker": "KOSPI", "period": "5d"}, is_owner=True)
    assert not res.get("error"), res
    val = res.get("value") or {}
    # yfinance returns data only for ^KS11; bare KOSPI yields empty / error.
    assert val.get("error") is None or "No data" not in str(val.get("error")), val
    assert val.get("current_price") is not None, val
    # Toolkit echoes the symbol it was given (resolved).
    assert val.get("ticker") in ("^KS11", "KOSPI")


# ── chart fetch: resolve + mpl success (no live TV) ───────────────────


def test_fetch_chart_sync_kospi_matplotlib_ready(tmp_path, monkeypatch):
    """Resolved KOSPI charts via mpl when remote TV is off."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "0")
    monkeypatch.delenv("RAVEN_CHART_SERVICE_URL", raising=False)
    # Point chart dir into tmp so we do not clutter data/
    from src.agent import chart_tools as ct

    monkeypatch.setattr(ct, "chart_dir", lambda: tmp_path)

    t0 = time.monotonic()
    result = fetch_chart_sync("KOSPI", "D", prefer_tv=True, allow_fallback=True)
    elapsed = time.monotonic() - t0

    assert result.get("image_ready") is True, result
    assert result.get("source") == "matplotlib"
    assert result.get("ticker") == "^KS11"
    path = result.get("image_path")
    assert path and Path(path).is_file()
    assert Path(path).stat().st_size > 500
    # Must finish well under CASUAL wall (yfinance + mpl is usually <30s)
    assert elapsed < 90.0, f"chart fetch too slow: {elapsed:.1f}s"


def test_fetch_chart_sync_bad_symbol_fails_fast_structured(monkeypatch, tmp_path):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "0")
    from src.agent import chart_tools as ct

    monkeypatch.setattr(ct, "chart_dir", lambda: tmp_path)

    t0 = time.monotonic()
    result = fetch_chart_sync("ZZZZNOTREAL999", "D", prefer_tv=False, allow_fallback=True)
    elapsed = time.monotonic() - t0
    assert result.get("image_ready") is False
    assert result.get("source") == "none"
    assert result.get("error")
    assert elapsed < 60.0, f"bad symbol hang: {elapsed:.1f}s"


def test_fetch_chart_sync_empty_ticker_structured():
    result = fetch_chart_sync("", "D", prefer_tv=False)
    assert result.get("image_ready") is False
    assert "empty" in (result.get("error") or "").lower()


# ── TV budget: timeout skips hard retry ───────────────────────────────


def test_tv_timeout_skips_hard_and_respects_budget(monkeypatch):
    """Snapshot timeout must not open a second hard attempt that burns the wall."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("RAVEN_CHART_TIMEOUT", "8")
    monkeypatch.setenv("RAVEN_CHART_CONNECT_TIMEOUT", "0.5")

    # Token file required by the path
    import tempfile
    from pathlib import Path as P

    tok = P(tempfile.gettempdir()) / "raven_chart_token_test_kospi.txt"
    tok.write_text("test-token", encoding="utf-8")
    monkeypatch.setattr("src.analysis.chart_service.CHART_SERVICE_TOKEN_FILE", str(tok))
    monkeypatch.setattr(
        "src.analysis.chart_service.CHART_SERVICE_URL",
        "http://127.0.0.1:9",
    )

    posts: list[str] = []

    class _FakeResp:
        status_code = 500
        headers: dict[str, str] = {"Content-Type": "application/json"}  # noqa: RUF012
        text = "nope"
        content = b""

        def json(self):
            return {"error": "fail"}

    def _fake_get(*_a, **_k):
        class H:
            status_code = 200
            content = b'{"ok":true,"tv_connected":true}'

            def json(self):
                return {"ok": True, "tv_connected": True}

        return H()

    def _fake_post(*_a, **kwargs):
        import requests

        body = kwargs.get("json") or {}
        posts.append(str(body.get("mode")))
        raise requests.Timeout("simulated TV hang")

    with (
        patch("requests.get", side_effect=_fake_get),
        patch("requests.post", side_effect=_fake_post),
    ):
        t0 = time.monotonic()
        res = _request_tv_chart_sync("^KS11", "D", mode="snapshot", max_total_s=12.0)
        elapsed = time.monotonic() - t0

    assert not res.ok
    assert "timeout" in (res.error or "").lower() or "budget" in (res.error or "").lower()
    # Only snapshot should have been attempted (hard skipped after timeout)
    assert posts == ["snapshot"], posts
    assert (
        "hard retry skipped" in (res.error or "").lower() or "timeout" in (res.error or "").lower()
    )
    assert elapsed < 20.0, f"TV budget not enforced: {elapsed:.1f}s"


def test_chart_tv_tool_uses_resolved_kospi_and_mpl(monkeypatch, tmp_path):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "0")
    from src.agent import chart_tools as ct

    monkeypatch.setattr(ct, "chart_dir", lambda: tmp_path)

    reg = ToolRegistry()
    res = reg.call("chart_tv", {"ticker": "KOSPI", "timeframe": "D"}, is_owner=True)
    assert not res.get("error") or res.get("attachment_path"), res
    val = res.get("value") or {}
    assert val.get("image_ready") is True, res
    assert val.get("source") == "matplotlib"
    assert val.get("ticker") == "^KS11"
    assert res.get("attachment_path") or val.get("image_path")


# ── CASUAL turn path: prefetch + mock model, no timeout copy ──────────


class _FakeClient:
    model = "test-fake"

    def chat(self, messages, **kwargs):
        # Model sees CHART PREFETCH grounding and returns a short grounded take.
        return {
            "role": "assistant",
            "content": (
                "KOSPI (^KS11) — South Korea composite. Prefetch chart is attached; "
                "levels from tools. Not financial advice."
            ),
            "tool_calls": None,
        }


def test_casual_kospi_agent_turn_no_timeout(monkeypatch, tmp_path):
    """Shipped ResearchAgent.run for 'What about KOSPI' under CASUAL wall.

    Remote TV off → mpl prefetch. Mock LLM so we do not need live API keys.
    Assert: non-empty reply, no agent timeout error, chart attach when ready.
    """
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "0")
    monkeypatch.delenv("RAVEN_CHART_SERVICE_URL", raising=False)
    from src.agent import chart_tools as ct
    from src.agent.loop import ResearchAgent
    from src.agent.memory import SessionMemory
    from src.agent.tools import ToolRegistry

    monkeypatch.setattr(ct, "chart_dir", lambda: tmp_path)

    mem = SessionMemory(
        root=tmp_path / "sessions",
        db_path=tmp_path / "agent_memory.db",
        max_messages=20,
        migrate_json=False,
    )
    agent = ResearchAgent(
        client=_FakeClient(),  # type: ignore[arg-type]
        tools=ToolRegistry(),
        memory=mem,
        max_tool_rounds=3,
        max_tokens=2048,
    )

    cancel = __import__("threading").Event()
    t0 = time.monotonic()
    result = agent.run(
        user_id=999001,
        user_text="What about KOSPI",
        user_name="test",
        is_owner=True,
        cancel_event=cancel,
    )
    elapsed = time.monotonic() - t0

    assert result.error is None, result
    assert result.error != "turn_cancelled"
    assert (result.text or "").strip()
    low = (result.text or "").lower()
    assert "timed out after" not in low
    assert "try a tighter ask" not in low
    assert "research turn hit the" not in low
    # Prefetch should have called chart (or legacy chart_tv alias) with resolved symbol
    pre_names = [t.get("name") for t in (result.tool_calls or []) if t.get("prefetched")]
    assert "chart" in pre_names or "chart_tv" in pre_names, result.tool_calls
    # Attachment preferred; if chart failed, text still non-timeout
    if result.attachments:
        assert Path(result.attachments[0]).is_file()
    # Must finish under CASUAL 180s wall with room to spare
    assert elapsed < 120.0, f"turn too slow for CASUAL wall: {elapsed:.1f}s"


def test_agent_dm_config_does_not_pin_timeout_to_180():
    """Gateway progressive walls need timeout=None on DM_CHAT_CONFIG."""
    from src.discord import config as dcfg

    assert dcfg.DM_CHAT_CONFIG.get("timeout") is None
    assert dcfg.DM_CHAT_CONFIG.get("turn_timeout_s") is None
    # Agent-side config (if loaded) must match — was hard-pinned 180 before
    from src.agent import config as acfg

    assert acfg.DM_CHAT_CONFIG.get("timeout") is None
