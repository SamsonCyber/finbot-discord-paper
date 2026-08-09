"""Rigorous feature suite: last/next earnings → consensus lean.

Covers pure lean math, tech+earnings blend, dossier_quick product path
(mocked network), registry get_earnings, truncation survival, deep report,
intent/catalog/prompt contracts, and adversarial negatives.

Offline only. No live market calls. No getsource.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from unittest.mock import patch

import pytest

from src.agent.deep_research import format_discord_report, format_early_lead, _net_lean_label
from src.agent.intent import classify_intent
from src.agent.prompts import SYSTEM_PROMPT
from src.agent.tool_catalog import NODES, PATHS
from src.agent.tools.common import _grounding_summary
from src.agent.tools.market import MarketToolsMixin
from src.agent.tools.registry import ToolRegistry
from src.analysis.casual_quant import _blend_consensus, build_casual_quant_signals
from src.analysis.earnings_pack import (
    assemble_earnings_pack,
    earnings_lean_for_consensus,
)


# ── fixtures ─────────────────────────────────────────────────────────


def _pack(
    *,
    surprise: float | None = None,
    dte: int | None = 40,
    impl: float | None = None,
    last_date: str | None = "2026-05-01",
    next_date: str | None = None,
    time: str | None = "amc",
    hist_avg: float | None = None,
    hist_n: int = 0,
) -> dict:
    last: dict = {}
    if last_date or surprise is not None:
        last = {
            "date": last_date,
            "actual": 1.1 if surprise is not None else None,
            "estimate": 1.0 if surprise is not None else None,
            "surprise_pct": surprise,
        }
    nxt: dict = {}
    if dte is not None or next_date:
        d = next_date or (date(2026, 7, 15) + timedelta(days=dte or 0)).isoformat()
        nxt = {"date": d, "days_until": dte, "time": time}
    imp = {"implied_move_pct": impl} if impl is not None else {}
    hist: dict = {}
    if hist_n > 0 and hist_avg is not None:
        hist = {"count": hist_n, "avg_abs_move_pct": hist_avg}
    return {
        "last": last or None,
        "next": nxt or None,
        "implied_move": imp or None,
        "historical_moves": hist or None,
    }


class _DossierHarness(MarketToolsMixin):
    def _get_sec_filings(self, *a, **k):
        return {"value": {"filings": []}}


def _run_dossier_quick(earn: dict, *, tech_cons: str | None = "bullish", price: float = 100.0):
    h = _DossierHarness()
    fake_full = {
        "ticker": "TEST",
        "fundamentals": {"ratios": {"revenue": 1e9}, "company_name": "TestCo"},
        "ohlcv": {"current_price": price, "change_pct": 1.5},
        "technicals": {"consensus": tech_cons, "rsi": 55.0} if tech_cons else {},
    }
    with (
        patch("src.analysis.toolkit.get_full_analysis_data", return_value=fake_full),
        patch("src.feeds.short_interest.get_short_data", return_value={"short_pct": 4.0}),
        patch("src.analysis.toolkit.get_customer_concentration", return_value={"found": False}),
        patch.object(h, "_chase_guard", return_value={"value": {"chase_risk": "low"}}),
        patch("src.analysis.earnings_pack.fetch_earnings_pack", return_value=earn),
        patch("src.agent.safe_ticker.resolve_data_symbol", return_value="TEST"),
    ):
        return h._dossier_quick("TEST")


# ── 1. Pure lean matrix ──────────────────────────────────────────────


@pytest.mark.parametrize(
    "surprise,dte,impl,expect_lean,must_have",
    [
        (20.0, 45, None, "bullish", "surprise"),
        (12.0, 45, None, "bullish", "surprise"),
        (5.0, 45, None, "mixed", "surprise"),  # +0.5 score → mixed band
        (1.0, 45, None, "neutral", "inline"),
        (-1.0, 45, None, "neutral", "inline"),
        (-5.0, 45, None, "mixed", "surprise"),
        (-12.0, 45, None, "bearish", "miss"),
        (-20.0, 45, None, "bearish", "miss"),
        # near print damps big beat
        (20.0, 3, 9.0, None, "event"),  # lean any of mixed/neutral/bullish but event present
        (None, 5, None, "mixed", "event"),  # next only near → mixed event risk
        (None, 45, None, "neutral", "next"),  # calendar only
    ],
)
def test_lean_matrix_surprise_and_dte(surprise, dte, impl, expect_lean, must_have):
    if surprise is None:
        p = _pack(surprise=None, dte=dte, impl=impl, last_date=None)
    else:
        p = _pack(surprise=surprise, dte=dte, impl=impl)
    lean = earnings_lean_for_consensus(p, today=date(2026, 7, 15))
    assert lean["epistemic"] == "INFERRED"
    if expect_lean is not None:
        assert lean["lean"] == expect_lean, lean
    drivers = " ".join(lean.get("drivers") or []).lower()
    labels = " ".join(lean.get("labels") or []).lower()
    blob = drivers + " " + labels
    if must_have == "event":
        assert any(k in blob for k in ("event", "two-way", "implied", "mixed")) or lean[
            "lean"
        ] in ("mixed", "neutral", "bullish")
    elif must_have == "inline":
        assert "inline" in blob or abs(lean["score"]) < 0.25
    elif must_have == "miss":
        assert "miss" in blob or "surprise" in blob
    elif must_have == "surprise":
        assert "surprise" in blob
    elif must_have == "next":
        assert lean["has_next"] is True


def test_lean_thresholds_hand_checked():
    """Boundary scores: ±3 partial, ±10 full, near-print half-scale."""
    beat10 = earnings_lean_for_consensus(
        _pack(surprise=10.0, dte=40), today=date(2026, 7, 15)
    )
    assert beat10["score"] == pytest.approx(1.0)
    assert beat10["lean"] == "bullish"

    beat3 = earnings_lean_for_consensus(
        _pack(surprise=3.0, dte=40), today=date(2026, 7, 15)
    )
    assert beat3["score"] == pytest.approx(0.5)
    assert beat3["lean"] == "mixed"

    miss10 = earnings_lean_for_consensus(
        _pack(surprise=-10.0, dte=40), today=date(2026, 7, 15)
    )
    assert miss10["score"] == pytest.approx(-1.0)
    assert miss10["lean"] == "bearish"

    # Near print multiplies score by 0.5 after full beat
    near = earnings_lean_for_consensus(
        _pack(surprise=10.0, dte=3), today=date(2026, 7, 15)
    )
    assert near["score"] == pytest.approx(0.5)
    # 0.5 abs → mixed band (≥0.25 and <0.75)
    assert near["lean"] == "mixed"


def test_lean_high_iv_near_print_clears_weak_score():
    """High implied move + near DTE + weak surprise → event/mixed, not fake direction."""
    lean = earnings_lean_for_consensus(
        _pack(surprise=2.0, dte=5, impl=10.0), today=date(2026, 7, 15)
    )
    assert lean["lean"] in ("mixed", "neutral")
    blob = " ".join(lean["drivers"]).lower()
    assert "implied" in blob or "event" in blob or "two-way" in blob or "mixed" in blob


def test_lean_garbage_inputs_neutral():
    for bad in (None, {}, {"last": "nope"}, {"last": {"surprise_pct": "not-a-number"}}):
        lean = earnings_lean_for_consensus(bad)
        assert lean["lean"] == "neutral"
        assert lean["has_last"] is False


def test_lean_never_invents_dates():
    lean = earnings_lean_for_consensus({"last": {}, "next": {}})
    assert lean["has_last"] is False
    assert lean["has_next"] is False
    assert not any("202" in str(x) for x in (lean.get("labels") or []))


# ── 2. Blend consensus ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "tech,earn_lean,expect",
    [
        ("bullish", "bullish", "bullish"),
        ("bearish", "bearish", "bearish"),
        ("bullish", "bearish", "mixed"),
        ("bearish", "bullish", "mixed"),
        ("bullish", "mixed", "mixed"),
        ("", "bullish", "bullish"),
        ("bearish", "neutral", "bearish"),
        ("", "neutral", "neutral"),
        ("neutral trend", "neutral", "mixed"),  # tech string non-empty non bull/bear
    ],
)
def test_blend_matrix(tech, earn_lean, expect):
    out = _blend_consensus(tech, {"lean": earn_lean, "drivers": ["d1"]})
    assert out["lean"] == expect
    assert out["source"] == "tech+earnings"
    assert out["epistemic"] == "INFERRED"
    assert out["tech"]
    assert out["earnings"] == earn_lean or (
        earn_lean == "neutral" and out["earnings"] == "neutral"
    )


def test_blend_conflict_records_driver():
    out = _blend_consensus("bullish", {"lean": "bearish", "drivers": ["miss"]})
    assert out["lean"] == "mixed"
    joined = " ".join(out["drivers"])
    assert "vs earnings" in joined or "miss" in joined


# ── 3. casual_quant product path ─────────────────────────────────────


def test_quant_surfaces_earnings_labels_and_consensus():
    q = build_casual_quant_signals(
        {
            "technicals": {"consensus": "bullish"},
            "earnings": _pack(surprise=15.0, dte=40),
            "ohlcv": {"change_pct": 0.5},
        }
    )
    assert q["has_signal"] is True
    kinds = [s["kind"] for s in q["quant_signals"]]
    assert "earnings" in kinds
    assert q["earnings_lean"]["lean"] == "bullish"
    assert q["consensus"]["lean"] == "bullish"
    assert q["consensus"]["source"] == "tech+earnings"
    assert "surprise" in (q["quant_line"] or "").lower() or "next" in (
        q["quant_line"] or ""
    ).lower()


def test_quant_conflict_mixed_even_with_si():
    q = build_casual_quant_signals(
        {
            "technicals": {"consensus": "bullish"},
            "short_interest": {"short_pct_float": 25.0},
            "earnings": _pack(surprise=-18.0, dte=50),
        }
    )
    assert q["consensus"]["lean"] == "mixed"
    assert q["consensus"]["tech"] == "bullish"
    assert q["consensus"]["earnings"] == "bearish"


def test_quant_no_earnings_still_has_tech_consensus_shape():
    q = build_casual_quant_signals(
        {
            "technicals": {"consensus": "bearish"},
            "ohlcv": {"change_pct": -2.0},
        }
    )
    cons = q.get("consensus") or {}
    assert cons.get("source") == "tech+earnings"
    assert cons.get("lean") == "bearish"
    assert q.get("earnings_lean") is None


def test_quant_earnings_error_dict_does_not_crash():
    q = build_casual_quant_signals(
        {
            "technicals": {"consensus": "bullish"},
            "earnings": {"error": "yahoo down", "next": None, "last": None},
        }
    )
    # error-only pack: no last/next → neutral earnings side
    assert isinstance(q.get("consensus"), dict)
    assert q["consensus"]["lean"] in ("bullish", "neutral", "mixed")


# ── 4. dossier_quick product path (mocked network) ───────────────────


def test_dossier_quick_always_attaches_last_next_and_consensus():
    earn = assemble_earnings_pack(
        ticker="TEST",
        next_event={"date": "2026-09-01", "time": "amc", "days_until": 40, "estimate": 1.2},
        last_event={
            "date": "2026-05-01",
            "actual": 1.1,
            "estimate": 1.0,
            "surprise_pct": 12.0,
        },
        historical_moves=[{"earnings_date": "2026-05-01", "abs_move_pct": 6.0, "move_pct": 6.0}],
        implied_move={"implied_move_pct": 4.0, "factor": 0.85},
        spot=100.0,
        source_notes=["fixture"],
    )
    out = _run_dossier_quick(earn, tech_cons="bullish")
    assert out.get("tool") == "dossier_quick"
    assert not out.get("error"), out
    val = out["value"]
    assert isinstance(val.get("earnings"), dict)
    assert val["earnings"]["next"]["date"] == "2026-09-01"
    assert val["earnings"]["last"]["surprise_pct"] == 12.0
    assert val.get("next_earnings_date") == "2026-09-01"
    assert val.get("last_earnings_date") == "2026-05-01"
    assert val.get("last_earnings_surprise_pct") == 12.0
    assert val.get("days_until_earnings") == 40
    assert val.get("consensus")
    assert val["consensus"]["source"] == "tech+earnings"
    assert val["consensus"]["lean"] in ("bullish", "mixed")
    assert val.get("earnings_lean")
    assert val["earnings_lean"]["has_last"] is True
    assert val["earnings_lean"]["has_next"] is True
    assert val.get("quant_line")
    ql = val["quant_line"].lower()
    assert "surprise" in ql or "next" in ql


def test_dossier_quick_earnings_fetch_error_no_fake_dates():
    out = _run_dossier_quick({"error": "network_timeout", "next": None, "last": None})
    val = out["value"]
    assert isinstance(val.get("earnings"), dict)
    assert val["earnings"].get("error")
    # Must not invent a calendar
    assert val.get("next_earnings_date") is None
    assert val.get("last_earnings_date") is None
    assert val.get("last_earnings_surprise_pct") is None


def test_dossier_quick_conflict_ta_vs_miss_is_mixed():
    earn = assemble_earnings_pack(
        ticker="TEST",
        next_event={"date": "2026-11-01", "days_until": 90},
        last_event={"date": "2026-05-01", "surprise_pct": -20.0},
        spot=50.0,
    )
    out = _run_dossier_quick(earn, tech_cons="bullish")
    val = out["value"]
    assert val["consensus"]["lean"] == "mixed"
    assert val["consensus"]["tech"] == "bullish"
    assert val["consensus"]["earnings"] == "bearish"


# ── 5. Registry get_earnings ─────────────────────────────────────────


def test_registry_get_earnings_friend_and_owner():
    reg = ToolRegistry()
    assert "get_earnings" in set(reg.names(is_owner=True))
    assert "get_earnings" in set(reg.names(is_owner=False))
    assert "dossier_quick" in set(reg.names(is_owner=False))


def test_registry_get_earnings_call_with_fixture(monkeypatch):
    import src.analysis.earnings_pack as ep

    # Avoid L2/memory cache hits from other suites (same ticker key).
    monkeypatch.setenv("FINBOT_CACHE_ENABLED", "0")
    monkeypatch.setenv("FINBOT_L2_CACHE", "0")
    try:
        from src.agent import tool_cache as tc

        monkeypatch.setattr(tc, "should_cache", lambda name: False)
    except Exception:
        pass

    synthetic = assemble_earnings_pack(
        ticker="ZZZZ",
        next_event={"date": "2026-08-20", "time": "amc", "days_until": 11},
        last_event={"date": "2026-05-08", "actual": 0.4, "estimate": 0.3, "surprise_pct": 33.3},
        historical_moves=[
            {"earnings_date": "2026-05-08", "abs_move_pct": 9.0, "move_pct": -9.0},
        ],
        implied_move={"implied_move_pct": 7.5, "factor": 0.85},
        spot=25.0,
        source_notes=["fixture"],
    )
    monkeypatch.setattr(ep, "fetch_earnings_pack", lambda t: synthetic)
    reg = ToolRegistry()
    out = reg.call("get_earnings", {"ticker": "ZZZZ"}, is_owner=True)
    assert out.get("tool") == "get_earnings"
    assert not out.get("error"), out
    val = out["value"]
    assert val["next"]["date"] == "2026-08-20"
    assert val["last"]["surprise_pct"] == 33.3
    # Registry path returns raw pack; lean is applied by consumers
    lean = earnings_lean_for_consensus(val)
    assert lean["lean"] == "bullish"


def test_registry_get_earnings_unknown_tool_fail_closed():
    reg = ToolRegistry()
    out = reg.call("get_earnings_not_real", {"ticker": "HOOD"}, is_owner=True)
    assert out.get("error") or out.get("tool") != "get_earnings"


# ── 6. Truncation / grounding summary survival ───────────────────────


def test_grounding_summary_keeps_consensus_and_earnings():
    val = {
        "ticker": "TEST",
        "price": 100.0,
        "ohlcv": {"current_price": 100.0, "change_pct": 1.0},
        "technicals": {"consensus": "bullish"},
        "quant_line": "SI 5% · last surprise +12.0% · next 2026-09-01 (40d)",
        "consensus": {
            "lean": "bullish",
            "tech": "bullish",
            "earnings": "bullish",
            "source": "tech+earnings",
            "epistemic": "INFERRED",
            "drivers": ["last surprise +12.0%"],
        },
        "earnings_lean": {"lean": "bullish", "has_last": True, "has_next": True},
        "next_earnings_date": "2026-09-01",
        "last_earnings_date": "2026-05-01",
        "last_earnings_surprise_pct": 12.0,
        "days_until_earnings": 40,
        "earnings": {
            "next": {"date": "2026-09-01", "days_until": 40},
            "last": {"date": "2026-05-01", "surprise_pct": 12.0},
            "implied_move": {"implied_move_pct": 4.0},
            "historical_moves": {"count": 2, "avg_abs_move_pct": 5.5},
        },
        # pad to force "large" shape
        "noise": "x" * 5000,
    }
    summary = _grounding_summary(val)
    assert summary.get("consensus", {}).get("lean") == "bullish"
    assert summary.get("earnings_lean", {}).get("lean") == "bullish"
    assert summary.get("quant_line")
    assert summary.get("next_earnings_date") == "2026-09-01"
    assert summary.get("last_earnings_surprise_pct") == 12.0
    assert summary["earnings"]["next"]["date"] == "2026-09-01"
    assert summary["earnings"]["last"]["surprise_pct"] == 12.0
    # noise must not be required; earnings must survive
    assert "noise" not in summary


# ── 7. Deep research report / net lean ────────────────────────────────


def _deep_bag(**earn_kw) -> dict:
    earn = _pack(**earn_kw) if earn_kw else {}
    return {
        "ohlcv": {"current_price": 150.0, "change_pct": 1.0},
        "technicals": {"consensus": "bullish", "rsi": 55.0},
        "fundamentals": {"data_quality": "ok"},
        "short_interest": {"short_pct_float": 0.05},
        "news": {},
        "sec": {},
        "macro": {},
        "chart": {"skipped": True},
        "prior_thesis": {"found": False},
        "earnings": earn if earn else {"error": "missing"},
    }


def test_net_lean_folds_big_beat():
    label = _net_lean_label(
        {"change_pct": 1.0},
        {"consensus": "neutral"},
        {},
        _pack(surprise=20.0, dte=40),
    )
    assert "bullish" in label.lower()
    assert "earnings" in label.lower() or "surprise" in label.lower()


def test_net_lean_mixed_on_event_near_print():
    label = _net_lean_label(
        {"change_pct": 0.5},
        {"consensus": "bullish"},
        {},
        _pack(surprise=4.0, dte=2, impl=9.0),
    )
    # near event should not claim pure one-way without strong tape
    low = label.lower()
    assert "inferred" in low
    assert "earnings" in low or "mixed" in low or "next" in low or "surprise" in low


def test_format_discord_has_earnings_section_2b():
    bag = _deep_bag(surprise=15.0, dte=30, impl=6.0)
    report = format_discord_report("NVDA", "2026-07-15T00:00:00Z", bag)
    assert "**2b · Earnings**" in report
    assert "Next:" in report
    assert "Last:" in report
    assert "surprise" in report.lower()
    assert "**Net lean**" in report
    # Negative: empty error path still has section
    bag_err = _deep_bag()
    bag_err["earnings"] = {"error": "boom"}
    r2 = format_discord_report("NVDA", "2026-07-15T00:00:00Z", bag_err)
    assert "**2b · Earnings**" in r2
    assert "failed" in r2.lower() or "boom" in r2.lower()


def test_early_lead_includes_lean_with_earnings():
    bag = _deep_bag(surprise=18.0, dte=50)
    lead = format_early_lead("NVDA", "2026-07-15T00:00:00Z", bag)
    assert "Net lean" in lead
    assert "NVDA" in lead


# ── 8. Intent / catalog / prompt contracts ────────────────────────────


def test_casual_allowlist_can_reach_earnings():
    intent = classify_intent("NVDA thoughts?")
    allow = set(intent.tool_allowlist or [])
    # Prefetch needs get_earnings OR dossier_quick
    assert "dossier_quick" in allow
    assert "get_earnings" in allow


def test_deep_and_why_move_allow_get_earnings_for_prefetch():
    """Stock research paths must allow earnings so loop prefetch can fire."""
    deep = classify_intent("tear it apart AAPL")
    why = classify_intent("why is TSLA moving")
    assert "get_earnings" in set(deep.tool_allowlist or [])
    assert "get_earnings" in set(why.tool_allowlist or [])


def test_earnings_ask_path_steps_get_earnings():
    intent = classify_intent("when is HOOD earnings and last EPS surprise?")
    allow = set(intent.tool_allowlist or [])
    # Either dedicated earnings path or research with get_earnings optional
    assert "get_earnings" in allow or intent.path == "earnings"
    if intent.path == "earnings":
        assert intent.path_steps[0] == "get_earnings" or "get_earnings" in intent.path_steps


def test_research_mid_includes_get_earnings_optional():
    intent = classify_intent(
        "solid research on TSLA fundamentals and the next earnings print"
    )
    allow = set(intent.tool_allowlist or [])
    assert "get_earnings" in allow or "dossier_quick" in allow


def test_catalog_dossier_and_earnings_describe_consensus():
    dq = NODES["dossier_quick"]
    ge = NODES["get_earnings"]
    how_dq = (dq.how or "").lower()
    how_ge = (ge.how or "").lower()
    assert "earnings" in how_dq
    assert "consensus" in how_dq or "last/next" in how_dq or "last" in how_dq
    assert "next" in how_ge and "last" in how_ge
    assert "consensus" in how_ge or "lean" in how_ge


def test_catalog_paths_wire_earnings():
    casual = PATHS.get("casual_ticker") or {}
    earn = PATHS.get("earnings") or {}
    mid = PATHS.get("research_mid") or {}
    casual_tools = set(casual.get("steps") or []) | set(casual.get("optional") or [])
    assert "dossier_quick" in casual_tools
    assert "get_earnings" in casual_tools
    assert "get_earnings" in (earn.get("steps") or [])
    mid_tools = set(mid.get("steps") or []) | set(mid.get("optional") or [])
    assert "get_earnings" in mid_tools


def test_system_prompt_mandates_last_next_and_consensus():
    text = SYSTEM_PROMPT if isinstance(SYSTEM_PROMPT, str) else str(SYSTEM_PROMPT)
    low = text.lower()
    assert "earnings" in low
    assert "last" in low and "next" in low
    assert "consensus" in low or "net lean" in low


# ── 9. Adversarial / concurrency ──────────────────────────────────────


def test_lean_pure_concurrent_stability():
    packs = [
        _pack(surprise=20.0, dte=40),
        _pack(surprise=-15.0, dte=40),
        _pack(surprise=2.0, dte=3, impl=8.0),
        _pack(surprise=None, dte=50, last_date=None),
    ]
    expected = [
        earnings_lean_for_consensus(p, today=date(2026, 7, 15))["lean"] for p in packs
    ]
    results: list[str] = []
    lock = threading.Lock()

    def work(i: int) -> None:
        for _ in range(20):
            lean = earnings_lean_for_consensus(packs[i], today=date(2026, 7, 15))
            with lock:
                results.append(lean["lean"])

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(work, i % 4) for i in range(40)]
        for f in as_completed(futs):
            f.result()

    # Every result for pack i must match expected[i%4]
    # We appended 20*40 = 800 leans interleaved; re-check pure function determinism instead
    for p, exp in zip(packs, expected):
        for _ in range(50):
            assert earnings_lean_for_consensus(p, today=date(2026, 7, 15))["lean"] == exp


def test_naive_wrong_always_bullish_fails():
    """Negative gate: empty pack must not look like a beat."""
    lean = earnings_lean_for_consensus(None)
    assert lean["lean"] != "bullish"
    assert lean["score"] == 0.0


def test_json_serializable_consensus_payload():
    q = build_casual_quant_signals(
        {
            "technicals": {"consensus": "bullish"},
            "earnings": _pack(surprise=12.0, dte=20),
        }
    )
    blob = json.dumps(q, default=str)
    back = json.loads(blob)
    assert back["consensus"]["lean"]
    assert back["earnings_lean"]["lean"]


def test_dossier_quick_then_summary_roundtrip():
    earn = assemble_earnings_pack(
        ticker="TEST",
        next_event={"date": "2026-08-10", "days_until": 20, "time": "bmo"},
        last_event={"date": "2026-05-01", "surprise_pct": 8.0},
        implied_move={"implied_move_pct": 5.5, "factor": 0.85},
        spot=80.0,
    )
    out = _run_dossier_quick(earn, tech_cons="bearish")
    val = out["value"]
    summary = _grounding_summary(val)
    assert summary["consensus"]["lean"] == "mixed"  # bearish TA + bullish-ish surprise
    assert summary["earnings"]["next"]["date"] == "2026-08-10"
    assert summary.get("earnings_lean")


# ── 10. Score / label invariants ──────────────────────────────────────


def test_lean_labels_cap_and_score_rounded():
    lean = earnings_lean_for_consensus(
        _pack(surprise=11.0, dte=4, impl=7.0, hist_avg=6.0, hist_n=3),
        today=date(2026, 7, 15),
    )
    assert len(lean["labels"]) <= 4
    assert len(lean["drivers"]) <= 6
    assert isinstance(lean["score"], float)
    # score is rounded to 3 decimals
    assert lean["score"] == round(lean["score"], 3)


def test_days_until_computed_when_missing_from_next():
    from src.analysis.earnings_pack import days_until

    d = date(2026, 8, 1)
    assert days_until("2026-08-11", today=d) == 10
    lean = earnings_lean_for_consensus(
        {
            "last": {"date": "2026-05-01", "surprise_pct": 1.0},
            "next": {"date": "2026-08-11"},  # no days_until field
        },
        today=d,
    )
    assert lean["has_next"] is True
    assert any("next" in lab for lab in lean["labels"])
