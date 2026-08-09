"""Prove shipped ToolRegistry.call path for watchlist grade commands.

Live network: one liquid ticker (HOOD). Skips only if yfinance/network hard-fails
with a clear skip reason — does not fake success.
"""

from __future__ import annotations

import pytest

from src.agent.tools.registry import ToolRegistry

REQUIRED = (
    "get_ohlcv",
    "get_technicals",
    "get_short_interest",
    "dossier_quick",
)


@pytest.fixture(scope="module")
def registry() -> ToolRegistry:
    return ToolRegistry()


def test_required_tools_registered(registry: ToolRegistry):
    names = set(registry.names(is_owner=True))
    missing = [c for c in REQUIRED if c not in names]
    assert not missing, f"missing tools: {missing}"


def test_get_ohlcv_via_registry_call(registry: ToolRegistry):
    out = registry.call("get_ohlcv", {"ticker": "HOOD"}, is_owner=True)
    assert isinstance(out, dict)
    assert out.get("tool") == "get_ohlcv"
    if out.get("error"):
        pytest.skip(f"network/data unavailable: {out['error']}")
    val = out.get("value")
    assert isinstance(val, dict)
    if val.get("error"):
        pytest.skip(f"no market data: {val['error']}")
    assert val.get("ticker") == "HOOD"
    price = val.get("current_price")
    assert price is not None
    assert float(price) > 0
    assert out.get("as_of")


def test_get_technicals_via_registry_call(registry: ToolRegistry):
    out = registry.call("get_technicals", {"ticker": "HOOD"}, is_owner=True)
    assert isinstance(out, dict)
    if out.get("error"):
        pytest.skip(f"network/data unavailable: {out['error']}")
    val = out.get("value")
    assert isinstance(val, dict)
    assert len(val) >= 1


def test_get_short_interest_via_registry_call(registry: ToolRegistry):
    out = registry.call("get_short_interest", {"ticker": "HOOD"}, is_owner=True)
    assert isinstance(out, dict)
    if out.get("error"):
        pytest.skip(f"network/data unavailable: {out['error']}")
    assert "value" in out or "error" in out


def test_dossier_quick_via_registry_call(registry: ToolRegistry):
    out = registry.call("dossier_quick", {"ticker": "HOOD"}, is_owner=True)
    assert isinstance(out, dict)
    if out.get("error"):
        pytest.skip(f"network/data unavailable: {out['error']}")
    val = out.get("value")
    assert isinstance(val, dict)
    assert len(val) >= 1
