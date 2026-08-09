"""
Community Dashboard — API response builders for community intelligence data.

Thin layer that reads from pre-aggregated community.db tables and formats
for JSON responses. No business logic — all computation happens on write
in community.py.
"""

from typing import Optional

from .community import (
    get_ticker_intelligence,
    get_regime_alerts,
    get_crowding_alerts,
    get_community_hypotheses,
    get_community_stats,
)


def get_dashboard_data(ticker: str = None) -> dict:
    """Full community intelligence dashboard payload."""
    data = {
        "regime_alerts": get_regime_alerts(),
        "crowding_alerts": get_crowding_alerts(),
        "stats": get_community_stats(),
        "top_hypotheses": _format_top_hypotheses(limit=10),
    }
    if ticker:
        data["ticker_intelligence"] = get_ticker_intelligence(ticker.upper())
    return data


def get_ticker_data(ticker: str) -> dict:
    """Per-ticker intelligence for the backtest page."""
    intel = get_ticker_intelligence(ticker.upper())
    if not intel:
        return {
            "ticker": ticker.upper(),
            "has_community_data": False,
        }

    return {
        "ticker": ticker.upper(),
        "has_community_data": True,
        "ensemble": {
            "weights": intel.get("ensemble_weights", {}),
            "sharpe": intel.get("ensemble_sharpe"),
            "hit_rate": intel.get("ensemble_hr"),
            "ic": intel.get("ensemble_ic"),
            "n_contributors": intel.get("n_contributors", 0),
        },
        "best_individual": {
            "hit_rate": intel.get("best_user_hr"),
            "user_id": intel.get("best_user_id"),
        },
        "crowding": {
            "score": intel.get("crowding_score", 0),
            "alert": intel.get("crowding_alert", False),
        },
        "regime": {
            "recent_hr": intel.get("avg_recent_hr"),
            "prior_hr": intel.get("avg_prior_hr"),
            "divergence": intel.get("regime_divergence", 0),
            "alert": (intel.get("regime_divergence") or 0) > 0.05,
        },
        "top_experiments": intel.get("top_experiments", []),
    }


def get_alerts_data() -> dict:
    """Combined regime + crowding alerts."""
    return {
        "regime": get_regime_alerts(),
        "crowding": get_crowding_alerts(),
    }


def _format_top_hypotheses(limit: int = 10) -> list:
    """Top community hypotheses by acceptance rate (promoted first)."""
    hyps = get_community_hypotheses("", limit=limit * 2)

    # Promoted first, then by acceptance rate
    promoted = [h for h in hyps if h.get("promoted")]
    others = [h for h in hyps if not h.get("promoted")]

    result = []
    for h in (promoted + others)[:limit]:
        result.append({
            "name": h["hypothesis"],
            "description": h.get("description", ""),
            "generator": h.get("generator", ""),
            "acceptance_rate": h.get("acceptance_rate", 0),
            "times_tested": h.get("times_tested", 0),
            "times_accepted": h.get("times_accepted", 0),
            "promoted": h.get("promoted", False),
            "tickers_accepted": h.get("tickers_accepted", []),
        })
    return result
