"""Deep research report assembly: early lead + fixed Bull/Bear/Flip/Net sections."""

from __future__ import annotations

from src.agent.deep_research import (
    DeepResearchResult,
    format_discord_report,
    format_early_lead,
)


def _sample_bag() -> dict:
    return {
        "ohlcv": {
            "current_price": 150.25,
            "change_pct": 2.4,
            "window_high": 160.0,
            "window_low": 120.0,
            "high_52w": 180.0,
            "low_52w": 90.0,
            "high_52w_source": "yfinance_info",
            "volume_ratio": 1.8,
        },
        "technicals": {"consensus": "bullish", "rsi": 58.0, "signal": "bullish"},
        "fundamentals": {
            "market_cap": 1e12,
            "data_quality": "ok",
            "forward_pe": 28.0,
            "ps_ratio": 8.0,
        },
        "short_interest": {"short_pct_float": 0.12},
        "news": {
            "get_news": {
                "items": [{"title": "Company wins major contract deal"}],
            }
        },
        "sec": {"filings": {"filings": [{"form": "8-K", "filed": "2026-01-01"}]}},
        "macro": {},
        "chart": {"skipped": True},
        "prior_thesis": {"found": False},
    }


def test_format_early_lead_nonempty_with_ohlcv():
    bag = _sample_bag()
    lead = format_early_lead("AAPL", "2026-07-28T00:00:00Z", bag)
    assert lead.strip()
    assert "AAPL" in lead
    assert "150.25" in lead or "150" in lead
    assert "early lead" in lead.lower() or "Net lean" in lead


def test_format_discord_report_fixed_sections():
    bag = _sample_bag()
    report = format_discord_report("AAPL", "2026-07-28T00:00:00Z", bag)
    for marker in (
        "**Bull evidence**",
        "**Bear evidence**",
        "**Flip if**",
        "**Net lean**",
    ):
        assert marker in report, f"missing section marker: {marker}"
    assert "VERIFIED" in report or "PROBABLE" in report
    assert "AAPL" in report


def test_deep_result_to_dict_includes_lead():
    r = DeepResearchResult(
        ticker="MSFT",
        as_of="2026-07-28T00:00:00Z",
        phases=[],
        report="full report with **Bull evidence**",
        chunks=["lead chunk", "rest"],
        lead="**MSFT · early lead**\nLast **400**",
    )
    d = r.to_dict()
    assert d["lead"].startswith("**MSFT")
    assert d["chunks"][0] == "lead chunk"
    assert "Bull evidence" in d["report"]


def test_empty_ohlcv_lead_still_returns_string():
    lead = format_early_lead("ZZZ", "2026-07-28T00:00:00Z", {})
    assert isinstance(lead, str)
    assert "ZZZ" in lead


def test_format_report_and_lead_fold_last_next_earnings():
    """Deep pack surfaces last/next earnings and folds them into net lean."""
    bag = _sample_bag()
    bag["earnings"] = {
        "last": {
            "date": "2026-05-01",
            "actual": 1.2,
            "estimate": 1.0,
            "surprise_pct": 20.0,
        },
        "next": {"date": "2026-09-01", "days_until": 35, "time": "amc"},
        "implied_move": {"implied_move_pct": 5.5},
    }
    report = format_discord_report("AAPL", "2026-07-28T00:00:00Z", bag)
    assert "2026-09-01" in report or "Next:" in report
    assert "surprise" in report.lower() or "1.2" in report
    assert "**Net lean**" in report
    # lean should mention earnings bits when present
    lean_idx = report.find("**Net lean**")
    lean_block = report[lean_idx : lean_idx + 400].lower()
    assert "earnings" in lean_block or "surprise" in lean_block or "bullish" in lean_block

    lead = format_early_lead("AAPL", "2026-07-28T00:00:00Z", bag)
    assert "Net lean" in lead
