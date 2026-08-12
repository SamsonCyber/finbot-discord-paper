"""Product chart primary must be remote TradingView, not lab matplotlib-as-TV.

Drives shipped finbot-audit modules:
  - src.discord.config (DEFAULT_TV_PRIMARY / CHART_SERVICE_URL)
  - src.analysis.chart_service (_request_tv_chart_sync, ChartResult)
  - src.analysis.chart_snapshot (normalize_source honesty)

No live TradingView required for these unit tests.
"""

from __future__ import annotations

import src.analysis.chart_service as cs
from src.analysis.chart_service import ChartResult, _request_tv_chart_sync
from src.analysis.chart_snapshot import (
    coerce_source_after_fallback,
    normalize_source,
    source_display_label,
)
from src.discord import config as dcfg


def test_default_primary_is_desktop_tv_not_empty():
    assert dcfg._DEFAULT_TV_PRIMARY == "http://192.168.1.247:8765"
    assert "192.168.1.247" in dcfg._DEFAULT_TV_PRIMARY
    assert dcfg._DEFAULT_TV_PRIMARY.endswith(":8765")
    # Product default is off-lab TV, not blank (old mpl-first trap).
    assert dcfg._DEFAULT_TV_PRIMARY.strip() != ""


def test_lab_mpl_port_is_not_default_primary():
    """CT matplotlib_pve historically used :8766 — must not be TV primary."""
    assert ":8766" not in dcfg._DEFAULT_TV_PRIMARY
    assert "matplotlib" not in dcfg._DEFAULT_TV_PRIMARY.lower()


def test_remote_off_disables_tv_request(monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "0")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://192.168.1.247:8765")
    out = _request_tv_chart_sync("AAPL", "D")
    assert out.ok is False
    assert out.source == "none"
    assert "disabled" in (out.error or "").lower() or "matplotlib" in (out.error or "").lower()


def test_request_tv_uses_env_url_when_set(monkeypatch):
    """Shipped _request_tv_chart_sync reads env primary (not hardcoded lab mpl)."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://192.168.1.247:8765")
    # Fail fast without token rather than calling live host.
    monkeypatch.setattr(cs, "_read_token", lambda: None)
    out = _request_tv_chart_sync("MSFT", "D")
    assert out.ok is False
    assert out.source == "none"
    assert "token" in (out.error or "").lower()


def test_matplotlib_pve_never_normalizes_to_tv():
    assert normalize_source("matplotlib_pve") == "matplotlib"
    assert normalize_source("matplotlib") == "matplotlib"
    assert normalize_source("mpl") == "matplotlib"
    assert normalize_source("fallback") == "matplotlib"
    assert normalize_source("tv") == "tv"
    assert normalize_source("tradingview") == "tv"
    assert normalize_source("matplotlib_pve") != "tv"


def test_source_display_never_calls_mpl_tradingview():
    assert "TradingView" not in source_display_label("matplotlib")
    assert "TradingView" not in source_display_label("matplotlib_pve")
    assert source_display_label("tv") == "TradingView"


def test_coerce_backup_cannot_keep_tv_label():
    assert (
        coerce_source_after_fallback("tv", is_backup=True, used_matplotlib_bytes=True)
        == "matplotlib"
    )
    assert coerce_source_after_fallback("tv", is_backup=False) == "tv"


def test_chart_result_normalizes_fallback_aliases():
    r = ChartResult(b"\x89PNG\r\n\x1a\n" + b"0" * 32, "matplotlib_pve", error="tv down")
    assert r.source == "matplotlib"
    assert r.is_fallback is True
    assert r.ok is True


def test_tv_failure_result_not_labeled_matplotlib():
    r = ChartResult(None, "none", "chart host unhealthy: connection refused")
    assert r.source == "none"
    assert r.source != "tv"
    assert r.ok is False


def test_module_doc_and_primary_disagree_with_lab_mpl_only():
    """Static: shipped config primary is desktop :8765, not CT :8766."""
    src = (dcfg.__file__ and open(dcfg.__file__, encoding="utf-8").read()) or ""
    assert "192.168.1.247:8765" in src
    assert "Remote TradingView chart host" in src or "primary product path" in src.lower()
