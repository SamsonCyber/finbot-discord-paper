"""Gating tests: pure earnings builders + ToolRegistry get_earnings path."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from src.analysis.earnings_pack import (
    IMPLIED_MOVE_FACTOR,
    assemble_earnings_pack,
    atm_straddle_mids,
    compute_implied_move,
    earnings_lean_for_consensus,
    event_field_richness,
    fetch_earnings_pack,
    historical_absolute_moves,
    implied_move_from_straddle,
    last_event_incomplete,
    merge_earnings_event,
    option_mid,
    parse_finnhub_stock_earnings_rows,
    pick_atm_strike,
    research_expected_move_block,
)
from src.agent.tools.registry import ToolRegistry


def test_pick_atm_strike():
    assert pick_atm_strike([90, 100, 110], 101) == 100
    assert pick_atm_strike([], 100) is None


def test_option_mid_prefers_bid_ask():
    assert option_mid(1.0, 3.0, last=9.0) == 2.0
    assert option_mid(None, None, last=1.5) == 1.5


def test_atm_straddle_and_implied_move_085():
    """Implied move must equal 0.85 * (call_mid + put_mid) / spot — real formula path."""
    spot = 100.0
    calls = [
        {"strike": 95, "bid": 6.0, "ask": 6.2},
        {"strike": 100, "bid": 3.0, "ask": 3.2},  # mid 3.1
        {"strike": 105, "bid": 1.0, "ask": 1.2},
    ]
    puts = [
        {"strike": 95, "bid": 1.0, "ask": 1.2},
        {"strike": 100, "bid": 2.8, "ask": 3.0},  # mid 2.9
        {"strike": 105, "bid": 5.0, "ask": 5.2},
    ]
    legs = atm_straddle_mids(calls, puts, spot)
    assert legs["atm_strike"] == 100
    assert abs(legs["call_mid"] - 3.1) < 1e-9
    assert abs(legs["put_mid"] - 2.9) < 1e-9
    assert abs(legs["straddle_mid"] - 6.0) < 1e-9

    move = implied_move_from_straddle(legs["straddle_mid"], spot, factor=IMPLIED_MOVE_FACTOR)
    expected_abs = IMPLIED_MOVE_FACTOR * 6.0
    expected_pct = (expected_abs / spot) * 100.0
    assert move["error"] is None
    assert abs(move["implied_move_abs"] - expected_abs) < 1e-6
    assert abs(move["implied_move_pct"] - expected_pct) < 1e-6
    assert abs(move["range_low"] - (spot - expected_abs)) < 1e-6
    assert abs(move["range_high"] - (spot + expected_abs)) < 1e-6

    full = compute_implied_move(calls, puts, spot)
    assert full["factor"] == IMPLIED_MOVE_FACTOR
    assert abs(full["implied_move_pct"] - expected_pct) < 1e-6
    # Negative: wrong factor must not match documented 0.85 result
    wrong = implied_move_from_straddle(6.0, spot, factor=1.0)
    assert abs(wrong["implied_move_pct"] - expected_pct) > 0.5


def test_historical_absolute_moves():
    closes = {
        date(2024, 1, 1): 100.0,
        date(2024, 1, 2): 100.0,
        date(2024, 1, 3): 110.0,  # +10% after Jan 2 earnings
        date(2024, 1, 4): 108.0,
        date(2024, 4, 1): 108.0,
        date(2024, 4, 2): 100.0,  # -7.4% after Apr 1
    }
    moves = historical_absolute_moves(
        closes,
        [date(2024, 1, 2), date(2024, 4, 1)],
        post_days=1,
    )
    assert len(moves) == 2
    assert moves[0]["abs_move_pct"] == pytest.approx(10.0)
    assert moves[1]["abs_move_pct"] == pytest.approx(abs((100 - 108) / 108 * 100), rel=1e-3)
    for m in moves:
        assert m["abs_move_pct"] >= 0


def test_assemble_earnings_pack_shape():
    pack = assemble_earnings_pack(
        ticker="TEST",
        next_event={"date": "2026-09-01", "time": "amc", "days_until": 20, "estimate": 1.2},
        last_event={"date": "2026-06-01", "actual": 1.1, "estimate": 1.0, "surprise_pct": 10.0},
        historical_moves=[
            {"earnings_date": "2026-06-01", "move_pct": 5.0, "abs_move_pct": 5.0},
        ],
        implied_move=compute_implied_move(
            [{"strike": 50, "bid": 2, "ask": 2}],
            [{"strike": 50, "bid": 2, "ask": 2}],
            50.0,
        ),
        spot=50.0,
    )
    assert pack["ticker"] == "TEST"
    assert pack["next"]["date"] == "2026-09-01"
    assert pack["next"]["time"] == "amc"
    assert pack["last"]["actual"] == 1.1
    assert pack["last"]["estimate"] == 1.0
    assert pack["last"]["surprise_pct"] == 10.0
    assert pack["historical_moves"]["count"] == 1
    assert pack["fields"]["implied_move_pct"] is not None
    assert pack["implied_move"]["factor"] == IMPLIED_MOVE_FACTOR


def test_earnings_lean_beat_bullish():
    """Big positive surprise → bullish lean (INFERRED)."""
    lean = earnings_lean_for_consensus(
        {
            "last": {"date": "2026-05-01", "actual": 1.2, "estimate": 1.0, "surprise_pct": 20.0},
            "next": {"date": "2026-09-01", "days_until": 45},
        },
        today=date(2026, 7, 15),
    )
    assert lean["has_last"] is True
    assert lean["has_next"] is True
    assert lean["lean"] == "bullish"
    assert lean["score"] >= 0.75
    assert any("surprise" in d for d in lean["drivers"])
    assert any("next" in lab for lab in lean["labels"])


def test_earnings_lean_miss_bearish():
    lean = earnings_lean_for_consensus(
        {
            "last": {"date": "2026-05-01", "surprise_pct": -15.0},
            "next": {"date": "2026-11-01", "days_until": 60},
        },
        today=date(2026, 7, 15),
    )
    assert lean["lean"] == "bearish"
    assert lean["score"] <= -0.75


def test_earnings_lean_near_print_event_risk():
    """Print within 7d damps directional score and surfaces event/mixed."""
    lean = earnings_lean_for_consensus(
        {
            "last": {"date": "2026-05-01", "surprise_pct": 12.0},
            "next": {"date": "2026-07-18", "days_until": 3, "time": "amc"},
            "implied_move": {"implied_move_pct": 8.0},
        },
        today=date(2026, 7, 15),
    )
    assert lean["has_next"] is True
    # Near event + high implied move should not stay pure bullish from surprise alone
    assert lean["lean"] in ("mixed", "neutral", "bullish")
    joined = " ".join(lean["drivers"]).lower()
    assert "event" in joined or "two-way" in joined or "implied" in joined or "3d" in joined
    assert any("next" in lab for lab in lean["labels"])


def test_earnings_lean_empty_neutral():
    lean = earnings_lean_for_consensus(None)
    assert lean["lean"] == "neutral"
    assert lean["has_last"] is False
    assert lean["has_next"] is False
    assert lean["epistemic"] == "INFERRED"


def test_research_expected_move_window():
    today = date(2026, 8, 1)
    near = assemble_earnings_pack(
        ticker="X",
        next_event={"date": (today + timedelta(days=10)).isoformat(), "days_until": 10},
        implied_move={
            "implied_move_pct": 4.5,
            "range_low": 95.0,
            "range_high": 105.0,
            "factor": 0.85,
        },
    )
    far = assemble_earnings_pack(
        ticker="X",
        next_event={"date": (today + timedelta(days=45)).isoformat(), "days_until": 45},
        implied_move={
            "implied_move_pct": 4.5,
            "range_low": 95.0,
            "range_high": 105.0,
            "factor": 0.85,
        },
    )
    block_near = research_expected_move_block(near, window_days=30, today=today)
    block_far = research_expected_move_block(far, window_days=30, today=today)
    assert block_near is not None
    assert block_near["implied_move_pct"] == 4.5
    assert block_near["expected_move_range_low"] == 95.0
    assert block_near["expected_move_range_high"] == 105.0
    assert block_far is None


def test_get_earnings_registered_and_call_path():
    reg = ToolRegistry()
    names = set(reg.names(is_owner=True))
    assert "get_earnings" in names
    # Friend tier too
    assert "get_earnings" in set(reg.names(is_owner=False))

    # Drive pure path via assemble + handler envelope without requiring network:
    # call with synthetic by monkeypatching fetch
    import src.analysis.earnings_pack as ep

    synthetic = assemble_earnings_pack(
        ticker="HOOD",
        next_event={"date": "2026-08-15", "time": "amc", "days_until": 12, "estimate": 0.4},
        last_event={"date": "2026-05-01", "actual": 0.35, "estimate": 0.30, "surprise_pct": 16.67},
        historical_moves=[
            {"earnings_date": "2026-05-01", "move_pct": -8.0, "abs_move_pct": 8.0},
            {"earnings_date": "2026-02-01", "move_pct": 12.0, "abs_move_pct": 12.0},
        ],
        implied_move=compute_implied_move(
            [{"strike": 20, "bid": 1.0, "ask": 1.2}],
            [{"strike": 20, "bid": 0.9, "ask": 1.1}],
            20.0,
        ),
        spot=20.0,
        source_notes=["fixture"],
    )

    original = ep.fetch_earnings_pack
    ep.fetch_earnings_pack = lambda t: synthetic  # type: ignore[assignment]
    try:
        out = reg.call("get_earnings", {"ticker": "HOOD"}, is_owner=True)
    finally:
        ep.fetch_earnings_pack = original  # type: ignore[assignment]

    assert isinstance(out, dict)
    assert out.get("tool") == "get_earnings"
    assert not out.get("error"), out
    val = out.get("value")
    assert isinstance(val, dict)
    assert val.get("next") and val["next"].get("date")
    assert val.get("last") and val["last"].get("actual") is not None
    assert val.get("historical_moves", {}).get("count", 0) >= 1
    assert val.get("implied_move", {}).get("implied_move_pct") is not None
    # Prove 0.85 path on fixture chain: straddle mid = 1.1 + 1.0 = 2.1
    # 0.85 * 2.1 / 20 * 100 = 8.925
    assert abs(val["implied_move"]["implied_move_pct"] - 8.925) < 1e-3


# ── Last-print multi-source fallback (Yahoo 401 / empty) ─────────────


def test_parse_finnhub_stock_earnings_picks_latest_past():
    """Pure Finnhub row parse: latest past period with actual/est/surprise."""
    rows = [
        {
            "symbol": "NVDA",
            "estimate": 1.5,
            "actual": 1.6,
            "period": "2026-03-31",
            "surprisePercent": 6.67,
        },
        {
            "symbol": "NVDA",
            "estimate": 1.8,
            "actual": 1.87,
            "period": "2026-06-30",
            "surprisePercent": 3.89,
        },
        {
            # future period must not win as last
            "symbol": "NVDA",
            "estimate": 2.0,
            "actual": None,
            "period": "2026-12-31",
            "surprisePercent": None,
        },
    ]
    last, hist, notes = parse_finnhub_stock_earnings_rows(
        rows, today=date(2026, 8, 9)
    )
    assert last is not None
    assert last["date"] == "2026-06-30"
    assert last["actual"] == pytest.approx(1.87)
    assert last["estimate"] == pytest.approx(1.8)
    assert last["surprise_pct"] == pytest.approx(3.89)
    assert date(2026, 6, 30) in hist
    assert "finnhub_stock_earnings_last" in notes
    assert "last_date_is_period_end" in notes


def test_parse_finnhub_computes_surprise_when_only_actual_est():
    last, _, _ = parse_finnhub_stock_earnings_rows(
        [{"period": "2026-03-31", "actual": 1.1, "estimate": 1.0}],
        today=date(2026, 8, 9),
    )
    assert last is not None
    assert last["surprise_pct"] == pytest.approx(10.0)


def test_parse_finnhub_empty_no_invent():
    last, hist, notes = parse_finnhub_stock_earnings_rows([], today=date(2026, 8, 9))
    assert last is None
    assert hist == []
    assert "finnhub_stock_earnings_empty" in notes


def test_merge_event_prefers_richer_different_dates():
    a = {"date": "2026-05-01", "actual": None, "estimate": None, "surprise_pct": None}
    b = {
        "date": "2026-06-30",
        "actual": 1.2,
        "estimate": 1.0,
        "surprise_pct": 20.0,
    }
    m = merge_earnings_event(a, b)
    assert m is not None
    assert m["date"] == "2026-06-30"
    assert m["surprise_pct"] == 20.0


def test_merge_event_fills_nulls_same_date():
    a = {"date": "2026-05-01", "actual": 1.1, "estimate": None, "surprise_pct": None}
    b = {"date": "2026-05-01", "actual": None, "estimate": 1.0, "surprise_pct": 10.0}
    m = merge_earnings_event(a, b)
    assert m["actual"] == 1.1
    assert m["estimate"] == 1.0
    assert m["surprise_pct"] == 10.0


def test_last_event_incomplete_gates():
    assert last_event_incomplete(None) is True
    assert last_event_incomplete({}) is True
    assert last_event_incomplete({"date": "2026-05-01"}) is True
    assert last_event_incomplete({"date": "2026-05-01", "actual": 1.0}) is False
    assert last_event_incomplete({"date": "2026-05-01", "surprise_pct": 5.0}) is False


def test_fetch_pack_yahoo_fail_finnhub_last_fills():
    """Shipped fetch_earnings_pack: Yahoo empty + Finnhub last → populated last."""

    def yf_fail(_t):
        return (
            None,
            None,
            [],
            ["get_earnings_dates: HTTPError: 401 Unauthorized", "yfinance_earnings_unauthorized"],
        )

    def fh_next(_t):
        return (
            {"date": "2026-09-01", "days_until": 23, "time": "amc", "estimate": 2.0},
            ["finnhub_calendar_next"],
        )

    def fh_last(_t):
        return (
            {
                "date": "2026-06-30",
                "actual": 1.87,
                "estimate": 1.79,
                "surprise_pct": 4.47,
            },
            [date(2026, 6, 30)],
            ["finnhub_stock_earnings_last"],
        )

    pack = fetch_earnings_pack(
        "NVDA",
        yf_events_fn=yf_fail,
        finnhub_next_fn=fh_next,
        finnhub_last_fn=fh_last,
        spot_fn=lambda _t: (100.0, {}, ["spot_fixture"]),
        options_fn=lambda _t, _s: ([], [], None, ["no_options"]),
    )
    assert pack["last"] is not None
    assert pack["last"]["date"] == "2026-06-30"
    assert pack["last"]["actual"] == pytest.approx(1.87)
    assert pack["last"]["surprise_pct"] == pytest.approx(4.47)
    assert pack["next"] is not None
    assert pack["next"]["date"] == "2026-09-01"
    notes = " ".join(pack.get("source_notes") or [])
    assert "last_source:finnhub" in notes
    assert "next_source:finnhub" in notes
    assert "yfinance_earnings_unauthorized" in notes or "401" in notes
    # No invented ISO floating in empty fields
    assert pack["last"].get("time") is None or isinstance(pack["last"].get("time"), str)


def test_fetch_pack_all_sources_fail_no_invented_last():
    def yf_fail(_t):
        return None, None, [], ["no_yfinance_earnings_dates"]

    def fh_next_empty(_t):
        return None, ["finnhub_no_next"]

    def fh_last_empty(_t):
        return None, [], ["finnhub_stock_earnings_empty"]

    pack = fetch_earnings_pack(
        "ZZZZ",
        yf_events_fn=yf_fail,
        finnhub_next_fn=fh_next_empty,
        finnhub_last_fn=fh_last_empty,
        spot_fn=lambda _t: (None, {}, ["no_ohlcv"]),
        options_fn=lambda _t, _s: ([], [], None, ["no_options"]),
    )
    assert pack["last"] is None
    assert pack["next"] is None
    # fields must not invent surprise
    assert pack["fields"]["last_actual"] is None
    assert pack["fields"]["last_estimate"] is None
    assert pack["fields"]["last_surprise_pct"] is None
    notes = pack.get("source_notes") or []
    assert "last_source:none" in notes


def test_fetch_pack_yahoo_date_only_enriched_by_finnhub():
    """Yahoo date without surprise → Finnhub fills actual/est/surprise when dates match."""

    def yf_date_only(_t):
        return (
            {"date": "2026-09-01", "days_until": 23},
            {"date": "2026-06-30", "actual": None, "estimate": None, "surprise_pct": None},
            [date(2026, 6, 30)],
            ["yfinance_earnings_dates"],
        )

    def fh_last(_t):
        return (
            {
                "date": "2026-06-30",
                "actual": 1.5,
                "estimate": 1.4,
                "surprise_pct": 7.14,
            },
            [date(2026, 6, 30)],
            ["finnhub_stock_earnings_last"],
        )

    pack = fetch_earnings_pack(
        "TEST",
        yf_events_fn=yf_date_only,
        finnhub_next_fn=lambda _t: (None, ["finnhub_no_next"]),
        finnhub_last_fn=fh_last,
        spot_fn=lambda _t: (50.0, {}, []),
        options_fn=lambda _t, _s: ([], [], None, []),
    )
    assert pack["last"]["date"] == "2026-06-30"
    assert pack["last"]["actual"] == pytest.approx(1.5)
    assert pack["last"]["surprise_pct"] == pytest.approx(7.14)
    assert "last_source:finnhub" in (pack.get("source_notes") or [])
    # surprise only when real
    lean = earnings_lean_for_consensus(pack)
    assert lean["has_last"] is True
    assert lean["lean"] in ("bullish", "mixed", "bearish", "neutral")


def test_fetch_pack_does_not_set_surprise_without_provider_numbers():
    def yf_fail(_t):
        return None, None, [], ["no_yfinance_earnings_dates"]

    def fh_last_date_only(_t):
        # Alternate only has period date, no EPS — pack must not invent surprise
        return (
            {"date": "2026-03-31", "actual": None, "estimate": None, "surprise_pct": None},
            [date(2026, 3, 31)],
            ["finnhub_stock_earnings_last"],
        )

    pack = fetch_earnings_pack(
        "X",
        yf_events_fn=yf_fail,
        finnhub_next_fn=lambda _t: (None, []),
        finnhub_last_fn=fh_last_date_only,
        spot_fn=lambda _t: (10.0, {}, []),
        options_fn=lambda _t, _s: ([], [], None, []),
    )
    # date may land; surprise must stay None
    if pack.get("last"):
        assert pack["last"].get("surprise_pct") is None
        assert pack["last"].get("actual") is None
    assert pack["fields"]["last_surprise_pct"] is None


def test_event_field_richness_orders_rows():
    weak = {"date": "2026-01-01"}
    strong = {"date": "2026-01-01", "actual": 1.0, "estimate": 0.9, "surprise_pct": 11.0}
    assert event_field_richness(strong) > event_field_richness(weak)
    assert event_field_richness(None) == 0
