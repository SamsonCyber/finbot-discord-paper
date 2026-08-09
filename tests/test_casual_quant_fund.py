"""Casual quant line + code-calculated fund ratios (shipped helpers)."""

from __future__ import annotations

import pytest

from src.analysis.casual_quant import build_casual_quant_signals, compute_ratio_fields
from src.analysis.fundamentals_pack import build_ratio_pack


def test_compute_ratio_fields_hand_checked():
    # Known inputs: revenue 100, GP 40 → GM 0.4; debt 50 cash 10 → net debt 40;
    # equity 80 → D/E 0.625; ebitda 20 → net_debt/ebitda 2.0
    ratios = {
        "revenue": 100.0,
        "gross_profit": 40.0,
        "free_cash_flow": 15.0,
        "total_debt": 50.0,
        "cash": 10.0,
        "stockholders_equity": 80.0,
        "ebitda": 20.0,
        "current_assets": 60.0,
        "current_liabilities": 30.0,
    }
    out = compute_ratio_fields(ratios)
    assert out["gross_margin"]["value"] == pytest.approx(0.4)
    assert out["gross_margin"]["source"] == "compute"
    assert out["fcf_margin"]["value"] == pytest.approx(0.15)
    assert out["net_debt"]["value"] == pytest.approx(40.0)
    assert out["debt_to_equity_ratio"]["value"] == pytest.approx(50.0 / 80.0)
    assert out["net_debt_to_ebitda"]["value"] == pytest.approx(2.0)
    assert out["current_ratio"]["value"] == pytest.approx(2.0)
    assert out["gross_margin"]["epistemic"] == "PROBABLE"


def test_build_casual_quant_from_si():
    pack = {
        "short_interest": {"short_pct_float": 22.5},
        "ohlcv": {"change_pct": 1.0},
    }
    q = build_casual_quant_signals(pack)
    assert q["has_signal"] is True
    assert q["quant_line"]
    assert any(s["kind"] == "short_interest" for s in q["quant_signals"])
    assert "22.5" in q["quant_line"] or "22" in q["quant_line"]


def test_build_casual_quant_chase_and_gex():
    pack = {
        "chase_guard": {"flags": ["day_move_ge_10pct"], "change_pct": 12.0},
        "options": {"put_call_ratio": 0.85, "net_gex": 1_500_000},
    }
    q = build_casual_quant_signals(pack)
    kinds = {s["kind"] for s in q["quant_signals"]}
    assert "chase" in kinds or "gex" in kinds or "put_call" in kinds
    assert q["has_signal"] is True


def test_build_casual_quant_earnings_into_consensus():
    """Last/next earnings land in quant_line and pack consensus (tech+earnings)."""
    pack = {
        "technicals": {"consensus": "bullish"},
        "earnings": {
            "last": {
                "date": "2026-05-01",
                "actual": 1.1,
                "estimate": 1.0,
                "surprise_pct": 12.0,
            },
            "next": {"date": "2026-09-01", "days_until": 40, "time": "amc"},
        },
    }
    q = build_casual_quant_signals(pack)
    assert q["has_signal"] is True
    assert any(s.get("kind") == "earnings" for s in q["quant_signals"])
    assert q.get("earnings_lean")
    assert q["earnings_lean"]["has_last"] is True
    assert q["earnings_lean"]["has_next"] is True
    cons = q.get("consensus") or {}
    assert cons.get("source") == "tech+earnings"
    assert cons.get("lean") in ("bullish", "mixed", "bearish", "neutral")
    assert cons.get("earnings") == q["earnings_lean"]["lean"]
    # quant_line should mention surprise or next print
    ql = (q.get("quant_line") or "").lower()
    assert "surprise" in ql or "next" in ql


def test_build_casual_quant_earnings_conflict_mixed():
    """Bullish TA + big miss → mixed consensus."""
    pack = {
        "technicals": {"consensus": "bullish"},
        "earnings": {
            "last": {"date": "2026-05-01", "surprise_pct": -18.0},
            "next": {"date": "2026-11-01", "days_until": 90},
        },
    }
    q = build_casual_quant_signals(pack)
    cons = q.get("consensus") or {}
    assert cons.get("lean") == "mixed"
    assert cons.get("tech") == "bullish"
    assert cons.get("earnings") == "bearish"


def test_build_ratio_pack_still_works_with_compute_overlay():
    info = {
        "totalRevenue": 200.0,
        "grossProfits": 80.0,
        "freeCashflow": 30.0,
        "totalDebt": 40.0,
        "totalCash": 5.0,
        "ebitda": 50.0,
    }
    stmts = {
        "balance_sheet": {
            "stockholders_equity": 100.0,
            "total_debt": 40.0,
            "cash": 5.0,
            "current_assets": 70.0,
            "current_liabilities": 35.0,
        },
        "gross_profit": 80.0,
        "fcf_stmt": 30.0,
        "ebitda_stmt": 50.0,
    }
    r = build_ratio_pack(info, stmts)
    computed = compute_ratio_fields(
        {
            "revenue": r["revenue"],
            "gross_profit": r["gross_profit"],
            "free_cash_flow": r["free_cash_flow"],
            "total_debt": r["total_debt"],
            "cash": r["cash"],
            "stockholders_equity": 100.0,
            "ebitda": r["ebitda"],
            "current_assets": 70.0,
            "current_liabilities": 35.0,
            "gross_margin": r.get("gross_margin"),
            "net_debt": r.get("net_debt"),
        }
    )
    # Hand-check: net debt 40-5=35
    assert computed["net_debt"]["value"] == pytest.approx(35.0)
    assert computed["current_ratio"]["value"] == pytest.approx(2.0)
