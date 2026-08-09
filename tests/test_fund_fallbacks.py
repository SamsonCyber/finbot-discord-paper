"""Fallback chain unit tests (no live network required for merge logic)."""

from __future__ import annotations

from src.analysis.fund_fallbacks import apply_fund_fallbacks, needs_fund_backup


def test_needs_backup_when_fcf_missing():
    assert needs_fund_backup({"revenue": 1e9, "gross_margin": 0.4, "market_cap": 1e10})
    assert needs_fund_backup({"error": "boom"})
    # Fully populated primary still may need BS cash — cash missing → backup
    full = {
        "revenue": 1e9,
        "free_cash_flow": 1e8,
        "gross_margin": 0.4,
        "market_cap": 1e10,
        "cash": 5e8,
        "total_assets": 2e9,
        "balance_sheet": {"cash": 5e8, "total_assets": 2e9},
    }
    assert needs_fund_backup(full) is False


def test_apply_fallbacks_noop_without_holes(monkeypatch):
    fund = {
        "revenue": 1e9,
        "free_cash_flow": 1e8,
        "gross_margin": 0.4,
        "market_cap": 1e10,
        "cash": 5e8,
        "total_assets": 2e9,
        "balance_sheet": {"cash": 5e8, "total_assets": 2e9},
        "ratios": {},
        "sources_used": ["yfinance"],
    }

    def _no_fh(*_a, **_k):
        return {"ok": False}

    def _no_sec(*_a, **_k):
        return {"ok": False}

    monkeypatch.setattr("src.analysis.fund_fallbacks.fetch_finnhub_metrics", _no_fh)
    monkeypatch.setattr("src.analysis.fund_fallbacks.fetch_sec_companyfacts", _no_sec)
    out = apply_fund_fallbacks("TEST", fund)
    assert out["revenue"] == 1e9
    assert out.get("fallback_used") == [] or out.get("fallback_used") is not None


def test_apply_fallbacks_fills_from_sec(monkeypatch):
    fund = {
        "revenue": None,
        "free_cash_flow": None,
        "gross_margin": None,
        "market_cap": None,
        "ratios": {},
        "balance_sheet": {},
        "sources_used": ["yfinance"],
    }

    monkeypatch.setattr(
        "src.analysis.fund_fallbacks.fetch_finnhub_metrics",
        lambda *_a, **_k: {
            "ok": True,
            "gross_margin": 0.45,
            "pe_ratio": 22.0,
            "market_cap": 3e12,
        },
    )
    monkeypatch.setattr(
        "src.analysis.fund_fallbacks.fetch_sec_companyfacts",
        lambda *_a, **_k: {
            "ok": True,
            "revenue": 100e9,
            "free_cash_flow": 20e9,
            "cash": 30e9,
            "total_assets": 200e9,
            "gross_margin": 0.44,
        },
    )
    out = apply_fund_fallbacks("TEST", fund)
    assert out["revenue"] == 100e9
    assert out["free_cash_flow"] == 20e9
    assert out["gross_margin"] in (0.45, 0.44)  # finnhub first then sec won't overwrite
    assert out["pe_ratio"] == 22.0
    assert out["cash"] == 30e9
    assert "finnhub" in out.get("sources_used", [])
    assert "sec_companyfacts" in out.get("sources_used", [])
    assert out.get("fallback_used")
