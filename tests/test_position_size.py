"""Gating: position size / 1R from levels + risk % (not demo stop)."""

from __future__ import annotations

import pytest

from src.analysis.position_size import (
    compute_position_size,
    compute_position_size_from_levels,
    resolve_invalidation_from_levels,
)
from src.agent.tools.registry import ToolRegistry


def test_compute_position_size_arithmetic():
    # entry 100, inv 90 → $10/share risk; equity 10k; risk 1% → $100 budget → 10 shares
    out = compute_position_size(
        entry=100.0,
        invalidation=90.0,
        risk_pct=1.0,
        account_equity=10_000.0,
        side="long",
    )
    assert out["error"] is None
    assert out["shares"] == 10
    assert out["one_r_dollars"] == pytest.approx(100.0)
    assert out["risk_per_share"] == pytest.approx(10.0)
    assert out["risk_budget_dollars"] == pytest.approx(100.0)


def test_wrong_stop_changes_shares():
    """Negative: different invalidation must change share count (no demo constant)."""
    a = compute_position_size(
        entry=50.0, invalidation=45.0, risk_pct=2.0, account_equity=20_000.0
    )
    b = compute_position_size(
        entry=50.0, invalidation=40.0, risk_pct=2.0, account_equity=20_000.0
    )
    assert a["shares"] != b["shares"]
    # 2% of 20k = 400; risk 5 → 80 shares; risk 10 → 40 shares
    assert a["shares"] == 80
    assert b["shares"] == 40


def test_resolve_invalidation_from_levels_long():
    levels = {
        "price": 100.0,
        "supports": [92.0, 88.0, 80.0],
        "resistances": [105.0, 110.0],
    }
    r = resolve_invalidation_from_levels(levels, side="long", entry=100.0)
    assert r["invalidation"] == 92.0
    assert r["source"] == "nearest_support"


def test_from_levels_reuses_support():
    levels = {
        "price": 200.0,
        "supports": [190.0, 180.0],
        "resistances": [210.0],
    }
    out = compute_position_size_from_levels(
        entry=200.0,
        levels=levels,
        risk_pct=1.0,
        account_equity=50_000.0,
        side="long",
    )
    # risk $500 / $10 per share = 50 shares
    assert out["error"] is None
    assert out["invalidation"] == 190.0
    assert out["shares"] == 50
    assert out["one_r_dollars"] == pytest.approx(500.0)
    assert out["invalidation_source"] == "nearest_support"


def test_position_size_via_registry():
    reg = ToolRegistry()
    if "position_size" not in set(reg.names(is_owner=True)):
        pytest.skip("position_size not registered in this build")
    out = reg.call(
        "position_size",
        {
            "entry": 40.0,
            "invalidation": 36.0,
            "risk_pct": 1.0,
            "account_equity": 10_000.0,
            "side": "long",
            "use_levels": False,
        },
        is_owner=True,
    )
    assert out.get("tool") == "position_size"
    assert not out.get("error"), out
    val = out.get("value")
    assert isinstance(val, dict)
    assert val.get("shares") == 25  # 100 / 4
    assert val.get("one_r_dollars") == pytest.approx(100.0)
    # Demo stop of e.g. 1.00 risk would give 100 shares — must not
    assert val.get("shares") != 100
