"""Durable inventory contract: tiers vs ToolRegistry vs tool_catalog.

Drives shipped modules after tool-surface consolidation.
"""

from __future__ import annotations

from src.agent.tiers import (
    FORBIDDEN,
    FRIEND_TOOLS,
    OWNER_ONLY,
    SURFACE_HIDDEN,
    get_tool_tier,
    is_allowed,
    is_model_surface,
)
from src.agent.tool_audit import inventory as audit_inventory
from src.agent.tool_catalog import NODES
from src.agent.tools.registry import ToolRegistry


def test_surface_hidden_aliases_not_listed_but_callable():
    reg = ToolRegistry()
    for name in ("chart_tv", "chart_quick", "web_search_ticker", "x_search_ticker"):
        assert name in SURFACE_HIDDEN
        assert name in reg._handlers
        assert name not in reg.names(is_owner=False)
        assert name not in reg.names(is_owner=True)
        assert is_model_surface(name, False) is False
        assert is_model_surface(name, True) is False
        # Friends may still call aliases (prefetch / old transcripts)
        assert is_allowed(name, False) is True


def test_friend_model_surface_excludes_legacy_packs_and_aliases():
    reg = ToolRegistry()
    friend = set(reg.names(is_owner=False))
    assert "chart" in friend
    assert "web_search" in friend
    assert "x_search" in friend
    assert "dossier_quick" in friend
    assert "list_scan_presets" in friend
    for name in SURFACE_HIDDEN:
        assert name not in friend
    for name in ("get_full_dossier", "dossier_deep", "deep_research"):
        assert name not in friend
        assert get_tool_tier(name) == "owner"
        assert is_allowed(name, False) is False
        assert is_allowed(name, True) is True


def test_position_size_and_elliott_registered_friend():
    reg = ToolRegistry()
    assert "position_size" in reg._handlers
    assert "elliott_wave" in reg._handlers
    assert "position_size" in reg.names(is_owner=False)
    assert "elliott_wave" in reg.names(is_owner=False)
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
        is_owner=False,
    )
    assert not out.get("error"), out
    assert (out.get("value") or {}).get("shares") == 25


def test_web_search_accepts_ticker_param():
    reg = ToolRegistry()
    # Should not validation-fail on ticker-only; may soft-fail network.
    out = reg.call(
        "web_search",
        {"ticker": "AAPL", "angle": "news", "limit": 3},
        is_owner=True,
    )
    assert out.get("tool") == "web_search"
    # query-or-ticker required path: no "query or ticker required"
    assert "query or ticker required" not in str(out.get("error") or "")


def test_x_search_accepts_ticker_param_shape():
    reg = ToolRegistry()
    # Handler signature accepts ticker; may fail if X backend down.
    out = reg.call("x_search", {"ticker": "AAPL", "limit": 3}, is_owner=True)
    assert out.get("tool") == "x_search"
    assert "query or ticker required" not in str(out.get("error") or "")


def test_get_fed_odds_in_catalog():
    assert "get_fed_odds" in NODES
    assert NODES["get_fed_odds"].family == "macro"


def test_owner_only_scan_custom_and_legacy_dossiers():
    for name in (
        "run_custom_scan",
        "run_crypto_scan",
        "discover_scan_fields",
        "dossier_deep",
        "get_full_dossier",
        "deep_research",
    ):
        assert name in OWNER_ONLY
        assert is_allowed(name, False) is False


def test_friend_surface_count_is_leaner_than_pre_consolidation():
    """Friend model surface should be well under the old 72 allowlist bloat."""
    reg = ToolRegistry()
    friend_surface = reg.names(is_owner=False)
    assert len(friend_surface) < 70
    assert len(friend_surface) >= 55
    # Hidden aliases not double-counted on surface
    assert len(set(friend_surface) & SURFACE_HIDDEN) == 0


def test_audit_inventory_still_runs():
    inv = audit_inventory()
    assert inv["registry_count"] >= 70
    assert "get_ohlcv" in inv["registry_tools"]
    assert "position_size" in inv["registry_tools"]
    assert "elliott_wave" in inv["registry_tools"]


def test_forbidden_unchanged_z_class():
    assert "shell" in FORBIDDEN
    assert "place_order" in FORBIDDEN
    reg = ToolRegistry()
    assert is_allowed("shell", True) is False
