"""SEC list → body → claim-audit path via shipped claim_audit helper."""

from __future__ import annotations

from src.agent.claim_audit import audit_claim_against_text
from src.agent.tool_catalog import NODES

# Offline EDGAR-shaped bodies (no network)
_BODIES = {
    "AAPL": (
        "Item 2.02 Results of Operations and Financial Condition. "
        "Apple Inc. reported quarterly revenue of $94.9 billion and "
        "services revenue growth driven by the App Store. "
        "The Company announced a share repurchase authorization of $110 billion."
    ),
    "NVDA": (
        "Item 8.01 Other Events. NVIDIA Corporation entered into a material definitive "
        "agreement for data center GPU supply. Backlog for Hopper and Blackwell systems "
        "remains elevated. Dilution from employee equity plans is disclosed in Note 12."
    ),
}


def test_audit_claim_supported_and_not_found_two_tickers():
    # True phrase for AAPL
    a_ok = audit_claim_against_text(
        "quarterly revenue of $94.9 billion App Store",
        _BODIES["AAPL"],
    )
    assert a_ok["verdict"] in ("SUPPORTED", "PARTIAL")
    assert a_ok["hit_count"] >= 1

    # False phrase for AAPL
    a_bad = audit_claim_against_text(
        "nuclear fusion reactor breakthrough on Mars colony",
        _BODIES["AAPL"],
    )
    assert a_bad["verdict"] in ("NOT_FOUND", "EMPTY", "PARTIAL")
    # Should not be strongly supported
    assert a_bad["verdict"] != "SUPPORTED" or a_bad["score"] < 0.35

    # True for NVDA
    n_ok = audit_claim_against_text(
        "material definitive agreement data center GPU backlog Blackwell",
        _BODIES["NVDA"],
    )
    assert n_ok["verdict"] in ("SUPPORTED", "PARTIAL")
    assert n_ok["hit_count"] >= 1

    # False for NVDA
    n_bad = audit_claim_against_text(
        "sold all GPU business to competitors immediately",
        _BODIES["NVDA"],
    )
    assert n_bad["verdict"] in ("NOT_FOUND", "PARTIAL", "EMPTY")


def test_catalog_deemphasizes_full_dossier():
    full = NODES.get("get_full_dossier")
    assert full is not None
    avoid = (full.avoid or "").lower()
    assert "legacy" in avoid or "prefer dossier_quick" in avoid or "never" in avoid
    quick = NODES["dossier_quick"]
    assert "get_full_dossier" in quick.prefer_over
    deep = NODES["deep_research"]
    assert "get_full_dossier" in deep.prefer_over
