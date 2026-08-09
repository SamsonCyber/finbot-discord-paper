"""Gating: main research pack attaches expected_move only when earnings ≤30d."""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import patch

from src.analysis.earnings_pack import (
    assemble_earnings_pack,
    research_expected_move_block,
)
from src.agent.tools.market import MarketToolsMixin


class _Harness(MarketToolsMixin):
    """Minimal mixin host for dossier_quick without full registry."""

    def _get_sec_filings(self, *a, **k):
        return {"value": {"filings": []}}


def _earnings_near(days: int, with_move: bool = True):
    today = date.today()
    d = today + timedelta(days=days)
    imp = None
    if with_move:
        imp = {
            "implied_move_pct": 5.1,
            "range_low": 94.9,
            "range_high": 105.1,
            "factor": 0.85,
            "atm_strike": 100.0,
            "straddle_mid": 6.0,
            "convention": "0.85 × ATM straddle mid / spot",
        }
    return assemble_earnings_pack(
        ticker="TEST",
        next_event={"date": d.isoformat(), "time": "bmo", "days_until": days},
        last_event={"date": "2025-01-01", "actual": 1.0, "estimate": 0.9, "surprise_pct": 11.1},
        historical_moves=[{"earnings_date": "2025-01-01", "abs_move_pct": 4.0, "move_pct": 4.0}],
        implied_move=imp,
        spot=100.0,
        source_notes=["fixture"],
    )


def test_research_block_within_and_outside_window():
    near = _earnings_near(7)
    far = _earnings_near(45)
    b_near = research_expected_move_block(near, window_days=30)
    b_far = research_expected_move_block(far, window_days=30)
    assert b_near is not None
    assert b_near["implied_move_pct"] == 5.1
    assert b_near["expected_move_range_low"] is not None
    assert b_far is None


def test_dossier_quick_attaches_expected_move_when_within_30d():
    """Drive real _dossier_quick code path with network legs mocked."""
    h = _Harness()
    fake_full = {
        "ticker": "TEST",
        "fundamentals": {"ratios": {"revenue": 1e9}, "company_name": "TestCo"},
        "ohlcv": {"current_price": 100.0},
    }
    earn = _earnings_near(12, with_move=True)

    with (
        patch("src.analysis.toolkit.get_full_analysis_data", return_value=fake_full),
        patch("src.feeds.short_interest.get_short_data", return_value={"short_pct": 5.0}),
        patch("src.analysis.toolkit.get_customer_concentration", return_value={"found": False}),
        patch.object(h, "_chase_guard", return_value={"value": {"chase_risk": "low"}}),
        patch(
            "src.analysis.earnings_pack.fetch_earnings_pack",
            return_value=earn,
        ),
        patch(
            "src.agent.safe_ticker.resolve_data_symbol",
            return_value="TEST",
        ),
    ):
        out = h._dossier_quick("TEST")

    assert out.get("tool") == "dossier_quick"
    val = out.get("value")
    assert isinstance(val, dict)
    assert "expected_move" in val
    assert val["expected_move"]["implied_move_pct"] == 5.1
    assert val.get("implied_move_pct") == 5.1
    assert val.get("expected_move_range_low") is not None
    assert val.get("expected_move_range_high") is not None
    assert val.get("days_until_earnings") == 12
    # Must not inject Elliott into main research card
    assert "elliott" not in val
    assert "elliott_wave" not in val


def test_dossier_quick_omits_forced_expected_move_when_far():
    h = _Harness()
    fake_full = {
        "ticker": "TEST",
        "fundamentals": {"ratios": {}, "company_name": "TestCo"},
    }
    earn = _earnings_near(50, with_move=True)

    with (
        patch("src.analysis.toolkit.get_full_analysis_data", return_value=fake_full),
        patch("src.feeds.short_interest.get_short_data", return_value={}),
        patch("src.analysis.toolkit.get_customer_concentration", return_value={"found": False}),
        patch.object(h, "_chase_guard", return_value={"value": {}}),
        patch("src.analysis.earnings_pack.fetch_earnings_pack", return_value=earn),
        patch("src.agent.safe_ticker.resolve_data_symbol", return_value="TEST"),
    ):
        out = h._dossier_quick("TEST")

    val = out.get("value")
    assert isinstance(val, dict)
    # Full earnings may still be present for tooling; expected_move must not be forced
    assert val.get("expected_move") is None or "expected_move" not in val
    assert val.get("implied_move_pct") is None or "implied_move_pct" not in val
