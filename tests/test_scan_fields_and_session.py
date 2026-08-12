"""
Behavior tests for screener stack improvements.

Domain moves:
- discover_scan_fields finds known field ids offline (no network).
- normalize_sort_by rejects unknown sorts without inventing silent wrong keys.
- tv_session.screen soft-fails and prefers cookies when present.
- scanner._run uses the session path (product DI inject, not source greps).
- ToolRegistry exposes discover_scan_fields and run_crypto_scan.
"""

from __future__ import annotations

import pandas as pd

# ── discover / sort (offline) ─────────────────────────────────────────


def test_discover_scan_fields_finds_rsi_offline():
    from src.feeds.scan_fields import discover_scan_fields

    out = discover_scan_fields("rsi", asset="stock", limit=20, include_tvscreener=False)
    assert out["ok"] is True
    ids = [f["id"] for f in out["fields"]]
    assert any("RSI" in i or "rsi" in i.lower() for i in ids), ids
    assert all(f["source"] == "finbot_scan_fields" for f in out["fields"])


def test_discover_scan_fields_empty_query_fails_closed():
    from src.feeds.scan_fields import discover_scan_fields

    out = discover_scan_fields("", asset="stock")
    assert out["ok"] is False
    assert out["fields"] == []
    assert "empty" in (out.get("error") or "").lower()


def test_discover_scan_fields_unknown_keyword_ok_empty_with_hint():
    from src.feeds.scan_fields import discover_scan_fields

    out = discover_scan_fields(
        "zzzznotafield999",
        asset="stock",
        limit=10,
        include_tvscreener=False,
    )
    assert out["ok"] is True
    assert out["fields"] == []
    assert out.get("hint")


def test_normalize_sort_by_known_and_unknown():
    from src.feeds.scan_fields import DEFAULT_SORT, normalize_sort_by

    ok, err = normalize_sort_by("RSI")
    assert ok == "RSI" and err is None

    ok2, err2 = normalize_sort_by("not_a_real_sort_field")
    assert ok2 == DEFAULT_SORT
    assert err2 is not None
    assert "unknown" in err2.lower()


def test_run_custom_scan_surfaces_sort_warning(monkeypatch):
    """Custom scan with bad sort still runs via _run; warning attached."""
    import src.scanner as scanner

    def fake_run(query):
        df = pd.DataFrame(
            {
                "name": ["NASDAQ:TEST"],
                "description": ["Test Co"],
                "close": [10.0],
                "change": [1.0],
                "change_abs": [0.1],
                "volume": [1_000_000],
                "relative_volume_10d_calc": [2.0],
                "market_cap_basic": [2e9],
                "RSI": [40.0],
            }
        )
        return 1, df

    monkeypatch.setattr(scanner, "_exec_query_fn", fake_run)
    # Clear cache so preset path does not mask
    scanner._scan_cache.clear()

    out = scanner.run_custom_scan(sort_by="garbage_sort_xyz", limit=5)
    assert "error" not in out or out.get("rows") is not None
    assert out.get("rows"), out
    assert out["rows"][0]["ticker"] == "TEST"
    assert out.get("sort_warning")
    assert out.get("sort_by") == "relative_volume_10d_calc"


def test_run_scan_preset_uses_injected_exec(monkeypatch):
    """Equity preset path must go through _run (session-capable), not bare HTTP."""
    import src.scanner as scanner

    calls = {"n": 0}

    def fake_run(query):
        calls["n"] += 1
        df = pd.DataFrame(
            {
                "name": ["NYSE:AAA"],
                "description": ["AAA Inc"],
                "close": [50.0],
                "change": [3.0],
                "change_abs": [1.5],
                "volume": [2_000_000],
                "relative_volume_10d_calc": [3.0],
                "market_cap_basic": [5e9],
                "RSI": [55.0],
            }
        )
        return 1, df

    monkeypatch.setattr(scanner, "_exec_query_fn", fake_run)
    scanner._scan_cache.clear()

    out = scanner.run_scan(preset="volume_surge", limit=5)
    assert calls["n"] >= 1
    assert out.get("rows")
    assert out["rows"][0]["ticker"] == "AAA"
    assert out.get("error") is None or "error" not in out


# ── tv_session.screen contract ────────────────────────────────────────


class _FakeQuery:
    def __init__(self, *, fail_auth: bool = False, fail_all: bool = False):
        self.fail_auth = fail_auth
        self.fail_all = fail_all
        self.calls: list[dict] = []

    def get_scanner_data(self, **kwargs):
        self.calls.append(dict(kwargs))
        if self.fail_all:
            raise RuntimeError("network down")
        if self.fail_auth and kwargs.get("cookies"):
            raise RuntimeError("cookie expired")
        return 1, pd.DataFrame({"name": ["NASDAQ:OK"], "close": [1.0]})


def test_tv_screen_prefers_cookies_then_falls_back(monkeypatch):
    from src.feeds import tv_session

    monkeypatch.setattr(
        tv_session,
        "load_cookies",
        lambda refresh=False: {"sessionid": "abc"},
    )
    q = _FakeQuery(fail_auth=True)
    count, df = tv_session.screen(q)
    assert count == 1
    assert len(df) == 1
    # First attempt with cookies, second without
    assert any("cookies" in c for c in q.calls)
    assert any(c == {} for c in q.calls)


def test_tv_screen_soft_fails_to_empty(monkeypatch):
    from src.feeds import tv_session

    monkeypatch.setattr(tv_session, "load_cookies", lambda refresh=False: None)
    q = _FakeQuery(fail_all=True)
    count, df = tv_session.screen(q)
    assert count == 0
    assert len(df) == 0


def test_tv_screen_no_cookie_still_works(monkeypatch):
    from src.feeds import tv_session

    monkeypatch.setattr(tv_session, "load_cookies", lambda refresh=False: None)
    q = _FakeQuery()
    count, df = tv_session.screen(q)
    assert count == 1
    assert list(df["name"]) == ["NASDAQ:OK"]
    assert q.calls == [{}]


def test_cookie_paths_prefer_finbot_secrets_dir(monkeypatch, tmp_path):
    from src.feeds import tv_session

    secrets = tmp_path / "finbot_secrets"
    secrets.mkdir()
    cookie_file = secrets / "tradingview_cookies.json"
    cookie_file.write_text('{"sessionid": "from_finbot_dir"}', encoding="utf-8")
    monkeypatch.setenv("FINBOT_SECRETS_DIR", str(secrets))
    monkeypatch.delenv("TV_SESSIONID", raising=False)
    tv_session._cache["loaded"] = False
    tv_session._cache["cookies"] = None
    cookies = tv_session.load_cookies(refresh=True)
    assert cookies is not None
    assert cookies.get("sessionid") == "from_finbot_dir"


# ── registry tools ────────────────────────────────────────────────────


def test_registry_discover_scan_fields():
    from src.agent.tools.registry import ToolRegistry

    reg = ToolRegistry()
    # Owner-tier tools (not on friend surface).
    assert "discover_scan_fields" in reg.names(is_owner=True)
    assert "run_crypto_scan" in reg.names(is_owner=True)

    res = reg.call("discover_scan_fields", {"query": "volume", "limit": 10}, is_owner=True)
    assert isinstance(res, dict), res
    body = res.get("value") if isinstance(res.get("value"), dict) else res
    assert body.get("ok") is True
    fields = body.get("fields") or []
    assert isinstance(fields, list)
    assert fields, "expected at least one volume-related field"
    # No broken tuple-repr ids
    assert not any(str(f.get("id", "")).startswith("(") for f in fields), fields


def test_registry_run_crypto_scan_soft_fail_or_rows():
    from src.agent.tools.registry import ToolRegistry

    reg = ToolRegistry()
    assert "run_crypto_scan" in reg.names(is_owner=True)
    res = reg.call("run_crypto_scan", {"limit": 5}, is_owner=True)
    assert isinstance(res, dict)
    body = res.get("value") if isinstance(res.get("value"), dict) else res
    # Soft-fail (missing package) or ok with rows/empty; must not raise
    assert "error" in body or body.get("ok") is True or "results" in body or "rows" in body
