"""
Guidance Layer — translates quantitative signals into plain English.

This module sits ON TOP of confidence.py. It calls compute_confidence()
to get scored signals, then maps each signal's state to human-readable
explanations using the text templates in guidance_text.py.

No LLM calls. No new signal computation. Pure deterministic rules.
Runs in <1ms.

Usage:
    from src.models.guidance import generate_guidance
    guidance = generate_guidance(metrics, context="entry")
    print(guidance["headline"])       # "GOOD TIME TO ENTER"
    print(guidance["explanation"])     # "Market is calm, buy pressure..."
    print(guidance["factors"])         # [{signal, verdict, detail}, ...]
"""

from __future__ import annotations

from typing import Optional

from src.models.confidence import compute_confidence
from src.models.guidance_text import (
    HEADLINES,
    METRIC_TOOLTIPS,
    RISK_DESCRIPTIONS,
    SIGNAL_EXPLANATIONS,
    SIGNAL_NAMES,
    SIZE_GUIDANCE,
)


def generate_guidance(
    metrics: dict,
    context: str = "entry",
    order_size_usd: Optional[float] = None,
) -> dict:
    """Generate structured plain English guidance from market metrics.

    Args:
        metrics: Dict of raw metric values (same format as compute_confidence).
        context: One of "entry" (should I buy?), "position" (should I hold?),
                 or "risk" (is this too dangerous?).
        order_size_usd: Optional dollar amount for size-specific guidance.

    Returns:
        {
            "headline": str,          # e.g. "GOOD TIME TO ENTER"
            "headline_type": str,     # "positive" | "caution" | "danger" | "neutral"
            "headline_icon": str,     # "check" | "warning" | "stop" | "wait"
            "explanation": str,       # 1-2 sentence plain English summary
            "factors": [...],         # per-signal breakdown
            "risk_level": str,        # "LOW" | "MODERATE" | "HIGH" | "EXTREME"
            "risk_explanation": str,  # plain English risk description
            "size_guidance": str,     # order size advice (if order_size_usd given)
            "what_to_watch": str,     # what would change the verdict
            "score": int,             # 0-100 confidence score (pass-through)
            "direction": str,         # "LONG" | "SHORT" | "NEUTRAL"
        }
    """
    # Get scored signals from confidence engine
    conf = compute_confidence(metrics)

    # Build per-signal factor list
    factors = _build_factors(conf["signals"])

    # Determine headline type from overall assessment
    headline_type = _determine_headline_type(conf)

    # Look up headline text
    icon, headline = HEADLINES.get(
        (headline_type, context),
        HEADLINES.get((headline_type, "entry"), ("wait", "ANALYZING...")),
    )

    # Build explanation from top contributing factors
    explanation = _build_explanation(conf, factors, context)

    # Risk description
    risk_explanation = RISK_DESCRIPTIONS.get(conf["risk_level"], "")

    # Size guidance
    size_guidance = _build_size_guidance(metrics, order_size_usd)

    # What to watch
    what_to_watch = _build_watch_list(conf["signals"], factors)

    return {
        "headline": headline,
        "headline_type": headline_type,
        "headline_icon": icon,
        "explanation": explanation,
        "factors": factors,
        "risk_level": conf["risk_level"],
        "risk_explanation": risk_explanation,
        "size_guidance": size_guidance,
        "what_to_watch": what_to_watch,
        "score": conf["score"],
        "direction": conf["direction"],
        "conviction": conf["conviction"],
        "summary": conf["summary"],
    }


def get_metric_tooltip(label: str, signal_state: Optional[str] = None) -> dict:
    """Get tooltip content for a MetricsBar metric.

    Args:
        label: The metric label as shown in MetricsBar (e.g. "VPIN", "OFI").
        signal_state: Optional current signal state for value-specific explanation.

    Returns:
        {
            "name": "Smart Money Activity",
            "description": "Measures smart money activity...",
            "current": "Safe — no informed traders detected"  (if signal_state given)
        }
    """
    # Map MetricsBar labels to signal names used in guidance_text
    label_to_signal = {
        "VPIN": "VPIN",
        "Imbalance": "Book Imbalance",
        "OFI": "Order Flow",
        "Momentum": "Momentum",
        "Z-Score": "Mean Reversion",
        "GEX": "GEX Regime",
        "Rel Vol": "Relative Volume",
        "Delta": "Order Flow",
    }

    signal_name = label_to_signal.get(label, label)
    human_name = SIGNAL_NAMES.get(signal_name, label)
    description = METRIC_TOOLTIPS.get(label, "")

    result = {
        "name": human_name,
        "description": description,
    }

    # Add current-state explanation if we know the signal state
    if signal_state and signal_name in SIGNAL_EXPLANATIONS:
        explanations = SIGNAL_EXPLANATIONS[signal_name]
        if signal_state in explanations:
            _, verdict, detail = explanations[signal_state]
            result["current"] = f"{verdict} — {detail}"

    return result


# ── Internal helpers ─────────────────────────────────────────────────────


def _determine_headline_type(conf: dict) -> str:
    """Choose headline type based on risk level and score.

    Priority order:
    1. EXTREME risk → always "danger" (safety first)
    2. HIGH risk → "danger" unless score is strongly positive
    3. Score-based for normal risk levels
    """
    risk = conf["risk_level"]
    score = conf["score"]

    if risk == "EXTREME":
        return "danger"

    if risk == "HIGH":
        # Even with high risk, a very strong bullish signal gets "caution" not "danger"
        if score >= 70:
            return "caution"
        return "danger"

    # Normal/moderate risk — use score
    if score >= 65:
        return "positive"
    if score >= 50:
        return "neutral"
    if score >= 35:
        return "caution"
    return "danger"


def _build_factors(signals: list[dict]) -> list[dict]:
    """Convert scored signals into human-readable factors.

    Returns factors sorted by absolute contribution (most impactful first).
    Only includes signals with non-zero contributions.
    """
    factors = []

    for sig in signals:
        name = sig["name"]
        state = sig["signal"]
        contribution = sig["contribution"]

        # Skip signals with no data or zero contribution
        if state == "NO_DATA" or contribution == 0:
            continue

        human_name = SIGNAL_NAMES.get(name, name)

        # Look up explanation
        color = "neutral"
        verdict = state.replace("_", " ").title()
        detail = ""

        if name in SIGNAL_EXPLANATIONS:
            explanations = SIGNAL_EXPLANATIONS[name]
            if state in explanations:
                color, verdict, detail = explanations[state]

        factors.append({
            "signal": human_name,
            "signal_key": name,
            "verdict": verdict,
            "detail": detail,
            "color": color,
            "contribution": contribution,
            "raw_value": sig.get("value"),
        })

    # Sort by absolute contribution, most impactful first
    factors.sort(key=lambda f: abs(f["contribution"]), reverse=True)

    return factors


def _build_explanation(conf: dict, factors: list[dict], context: str) -> str:
    """Build a 1-2 sentence plain English explanation from top factors."""
    score = conf["score"]
    direction = conf["direction"]
    risk = conf["risk_level"]

    if not factors:
        return "Not enough data to assess market conditions yet."

    # Take top 2-3 factors
    top = factors[:3]

    # Build explanation based on context and direction
    if risk in ("EXTREME", "HIGH"):
        # Lead with the danger
        danger_factors = [f for f in top if f["color"] == "red"]
        if danger_factors:
            lead = danger_factors[0]["detail"]
        else:
            lead = "Market conditions are risky."

        safe_factors = [f for f in top if f["color"] == "green"]
        if safe_factors:
            return f"{lead} However, {safe_factors[0]['detail'].lower()}"
        return lead

    if direction == "LONG":
        bullish = [f for f in top if f["contribution"] > 0]
        if len(bullish) >= 2:
            return f"{bullish[0]['detail']} Additionally, {bullish[1]['detail'].lower()}"
        if bullish:
            return bullish[0]["detail"]
        return "Signals are slightly positive but mixed."

    if direction == "SHORT":
        bearish = [f for f in top if f["contribution"] < 0]
        if len(bearish) >= 2:
            return f"{bearish[0]['detail']} Additionally, {bearish[1]['detail'].lower()}"
        if bearish:
            return bearish[0]["detail"]
        return "Signals are slightly negative but mixed."

    # NEUTRAL
    return "Market signals are mixed — no clear direction. Wait for a clearer setup."


def _build_size_guidance(metrics: dict, order_size_usd: Optional[float]) -> str:
    """Generate order sizing advice based on Kyle's Lambda."""
    kyle = metrics.get("kyle_lambda")

    if kyle is None:
        return SIZE_GUIDANCE["NO_DATA"]

    # Determine liquidity tier
    if kyle < 0.001:
        tier = "VERY_LIQUID"
    elif kyle < 0.002:
        tier = "LIQUID"
    elif kyle < 0.005:
        tier = "NORMAL"
    elif kyle < 0.01:
        tier = "THIN"
    else:
        tier = "ILLIQUID"

    base = SIZE_GUIDANCE[tier]

    # If we know the order size, add specific price impact estimate
    if order_size_usd and kyle > 0:
        # Rough estimate: price impact ≈ lambda × sqrt(order_size / avg_trade_size)
        # Simplified: just show whether the order is "small" or "large" relative to liquidity
        impact_bps = kyle * order_size_usd * 100  # very rough approximation
        if impact_bps < 1:
            return f"Your ${order_size_usd:,.0f} order will barely move the price. {base}"
        elif impact_bps < 10:
            return f"Your ${order_size_usd:,.0f} order may move the price slightly. {base}"
        else:
            return f"Your ${order_size_usd:,.0f} order could move the price noticeably. Consider splitting into smaller pieces."

    return base


def _build_watch_list(signals: list[dict], factors: list[dict]) -> str:
    """Generate "what to watch" based on current signal states.

    Tells the user what would change the current verdict — what signal
    flip or threshold crossing they should monitor.
    """
    watches = []

    for sig in signals:
        name = sig["name"]
        state = sig["signal"]
        value = sig.get("value")

        if state == "NO_DATA":
            continue

        # VPIN — most critical to watch
        if name == "VPIN":
            if state == "SAFE" and value is not None:
                watches.append(
                    "Watch VPIN — if it spikes above 0.5, smart money may be entering."
                )
            elif state in ("HIGH", "TOXIC") and value is not None:
                watches.append(
                    "VPIN is elevated — wait for it to drop below 0.5 before entering."
                )

        # GEX regime flip
        elif name == "GEX Regime":
            if state in ("POSITIVE", "STRONG_POSITIVE"):
                watches.append(
                    "If GEX flips negative, expect bigger swings — tighten stops."
                )
            elif state in ("NEGATIVE", "SLIGHTLY_NEGATIVE"):
                watches.append(
                    "GEX is negative — moves will be amplified. Use smaller positions."
                )

        # Order flow shift
        elif name == "Order Flow":
            if state == "ACCUMULATING":
                watches.append(
                    "Flow is bullish — watch for a shift to distribution as a sell signal."
                )
            elif state == "DISTRIBUTING":
                watches.append(
                    "Flow is bearish — watch for accumulation to begin as a buy signal."
                )

    if not watches:
        return "No specific alerts to watch for right now."

    # Return top 2 most important watches
    return " ".join(watches[:2])
