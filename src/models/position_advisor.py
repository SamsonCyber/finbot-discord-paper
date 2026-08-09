"""
Position Advisor — Regime change detection for common stock holders.

This is NOT an HFT scalping tool. It's for people who hold shares for
days/weeks/months and want to know:
  - "Should I add more shares here?"
  - "Is it time to trim?"
  - "Is something fundamentally changing — should I get out?"

The advisor monitors 8 alarm channels and produces actionable
recommendations: HOLD, ADD ON DIP, TRIM, REDUCE, EXIT.

Key insight: transaction costs are irrelevant here. A $0.01 spread
on a stock you hold for weeks is noise. The question is regime
detection, not spread capture.
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional, Dict
from enum import Enum


class Severity(str, Enum):
    """Alarm severity levels."""
    CLEAR = "clear"       # No issues
    WATCH = "watch"       # Be aware, no action needed
    CAUTION = "caution"   # Consider reducing position
    EXIT = "exit"         # Get out — something is wrong


class Action(str, Enum):
    """Position recommendations."""
    STRONG_BUY = "strong_buy"     # Add aggressively
    ADD_ON_DIP = "add_on_dip"     # Add if price pulls back to support
    HOLD = "hold"                 # Stay in, no changes
    TRIM = "trim"                 # Take some profits
    REDUCE = "reduce"             # Cut position significantly
    EXIT = "exit"                 # Close entire position


@dataclass
class Alarm:
    """A single alarm trigger."""
    channel: str          # Which signal triggered this
    severity: Severity
    title: str            # Short headline
    detail: str           # Explanation
    metric_value: float   # The actual value that triggered it
    threshold: float      # What threshold was crossed
    triggered_at: float = field(default_factory=time.time)


@dataclass
class PositionContext:
    """User's position context for personalized advice."""
    symbol: str
    shares: int = 0
    avg_cost: float = 0.0
    current_price: float = 0.0

    @property
    def pnl_dollars(self) -> float:
        return (self.current_price - self.avg_cost) * self.shares

    @property
    def pnl_pct(self) -> float:
        if self.avg_cost <= 0:
            return 0.0
        return (self.current_price - self.avg_cost) / self.avg_cost * 100

    @property
    def position_value(self) -> float:
        return self.current_price * self.shares


@dataclass
class PositionAdvice:
    """Complete position advisory output."""
    symbol: str
    action: Action
    confidence: float         # 0-1 how confident in the recommendation

    # Position context
    shares: int = 0
    avg_cost: float = 0.0
    current_price: float = 0.0
    pnl_pct: float = 0.0
    pnl_dollars: float = 0.0

    # Regime
    regime: str = ""          # "ACCUMULATION", "DISTRIBUTION", "TRENDING", "CHOPPY"
    regime_detail: str = ""

    # Alarms
    alarms: List[dict] = field(default_factory=list)
    alarm_count_by_severity: Dict[str, int] = field(default_factory=dict)

    # Action details
    headline: str = ""        # One-line summary
    reasoning: str = ""       # Why this recommendation
    levels: Dict[str, float] = field(default_factory=dict)  # Key price levels

    # Reassessment
    next_check_trigger: str = ""  # What would change this advice

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "action": self.action.value,
            "confidence": round(self.confidence, 2),
            "position": {
                "shares": self.shares,
                "avg_cost": round(self.avg_cost, 2),
                "current_price": round(self.current_price, 2),
                "pnl_pct": round(self.pnl_pct, 2),
                "pnl_dollars": round(self.pnl_dollars, 2),
            },
            "regime": self.regime,
            "regime_detail": self.regime_detail,
            "alarms": self.alarms,
            "alarm_summary": self.alarm_count_by_severity,
            "headline": self.headline,
            "reasoning": self.reasoning,
            "levels": {k: round(v, 2) for k, v in self.levels.items()},
            "next_check_trigger": self.next_check_trigger,
        }


def evaluate_position(
    position: PositionContext,
    signals: dict,
    vol_profile: Optional[dict] = None,
    social: Optional[dict] = None,
    congress: Optional[list] = None,
    earnings_days: Optional[int] = None,
) -> PositionAdvice:
    """
    Evaluate a position and produce actionable advice.

    Args:
        position: User's current position
        signals: Dict of current signal values from the quant engine
            Expected keys: vpin, order_flow, book_imbalance, momentum,
            mean_reversion, vwap_position, gex_regime, relative_volume,
            kyle_lambda, dark_pool, confidence_score
        vol_profile: Volatility profile dict (from /api/profile/{symbol})
        social: Social intelligence dict (from /api/social/intel/{symbol})
        congress: Congressional trades list
        earnings_days: Days until next earnings
    """
    symbol = position.symbol
    alarms: List[Alarm] = []

    # Default values for missing signals
    vpin = signals.get("vpin", 0.3)
    order_flow = signals.get("order_flow", 0)
    book_imbalance = signals.get("book_imbalance", 0.5)
    momentum = signals.get("momentum", 0)
    vwap_position = signals.get("vwap_position", 0)  # + = above VWAP
    gex_regime = signals.get("gex_regime", "positive")
    relative_volume = signals.get("relative_volume", 1.0)
    confidence = signals.get("confidence_score", 50) / 100
    dark_pool = signals.get("dark_pool", "none")

    # ─── ALARM 1: Institutional Exodus (Order Flow) ───
    if order_flow < -0.6:
        alarms.append(Alarm(
            channel="institutional_flow",
            severity=Severity.EXIT,
            title="Institutional selling detected",
            detail=f"Order flow imbalance at {order_flow:.2f} — sustained selling pressure. "
                   f"Smart money is exiting this name.",
            metric_value=order_flow,
            threshold=-0.6,
        ))
    elif order_flow < -0.3:
        alarms.append(Alarm(
            channel="institutional_flow",
            severity=Severity.CAUTION,
            title="Negative order flow",
            detail=f"Order flow at {order_flow:.2f} — more sellers than buyers. "
                   f"Watch for sustained selling over multiple hours.",
            metric_value=order_flow,
            threshold=-0.3,
        ))

    # ─── ALARM 2: Volume Death ───
    if relative_volume < 0.4:
        alarms.append(Alarm(
            channel="volume",
            severity=Severity.WATCH,
            title="Volume drying up",
            detail=f"Relative volume at {relative_volume:.1f}x average. "
                   f"Nobody is trading this stock. Low volume can precede sharp moves "
                   f"in either direction — stay alert.",
            metric_value=relative_volume,
            threshold=0.4,
        ))
    elif relative_volume > 3.0:
        alarms.append(Alarm(
            channel="volume",
            severity=Severity.CAUTION,
            title="Unusual volume spike",
            detail=f"Volume at {relative_volume:.1f}x average. "
                   f"Something is happening — check news and flow direction.",
            metric_value=relative_volume,
            threshold=3.0,
        ))

    # ─── ALARM 3: Momentum Collapse ───
    if momentum < -0.5:
        alarms.append(Alarm(
            channel="momentum",
            severity=Severity.CAUTION,
            title="Momentum breaking down",
            detail=f"Momentum score at {momentum:.2f}. Price is accelerating "
                   f"to the downside. If this continues for a full session, "
                   f"consider reducing.",
            metric_value=momentum,
            threshold=-0.5,
        ))
    elif momentum < -0.8:
        alarms.append(Alarm(
            channel="momentum",
            severity=Severity.EXIT,
            title="Momentum collapse",
            detail=f"Momentum at {momentum:.2f} — strong downtrend. "
                   f"Buyers have capitulated.",
            metric_value=momentum,
            threshold=-0.8,
        ))

    # ─── ALARM 4: VPIN Spike (Informed Trading) ───
    vpin_threshold = 0.6
    if vol_profile and vol_profile.get("thresholds"):
        vpin_threshold = vol_profile["thresholds"].get("vpin_danger", 0.65)

    if vpin > vpin_threshold:
        alarms.append(Alarm(
            channel="vpin",
            severity=Severity.EXIT,
            title="Informed flow detected (VPIN critical)",
            detail=f"VPIN at {vpin:.3f} (threshold: {vpin_threshold:.3f}). "
                   f"Someone with better information is trading aggressively. "
                   f"You're on the wrong side of an information asymmetry.",
            metric_value=vpin,
            threshold=vpin_threshold,
        ))
    elif vpin > vpin_threshold * 0.8:
        alarms.append(Alarm(
            channel="vpin",
            severity=Severity.CAUTION,
            title="Elevated informed flow (VPIN rising)",
            detail=f"VPIN at {vpin:.3f}, approaching danger threshold. "
                   f"Monitor closely — could be earnings leak, deal rumor, "
                   f"or block trade.",
            metric_value=vpin,
            threshold=vpin_threshold * 0.8,
        ))

    # ─── ALARM 5: GEX Flip ───
    if gex_regime in ("negative", "NEGATIVE"):
        alarms.append(Alarm(
            channel="gex",
            severity=Severity.CAUTION,
            title="Gamma exposure negative — volatility amplified",
            detail="Market makers are now amplifying moves instead of dampening them. "
                   "Expect larger swings in both directions. "
                   "Consider tightening stops or reducing position size.",
            metric_value=-1,
            threshold=0,
        ))

    # ─── ALARM 6: VWAP Breakdown ───
    if vwap_position < -0.5:
        alarms.append(Alarm(
            channel="vwap",
            severity=Severity.CAUTION,
            title="Price below VWAP — sellers in control",
            detail=f"Price is {abs(vwap_position):.1f}% below session VWAP. "
                   f"Institutional buyers benchmark against VWAP — being below it "
                   f"means the day's buyers are underwater.",
            metric_value=vwap_position,
            threshold=-0.5,
        ))

    # ─── ALARM 7: Congressional Selling ───
    if congress:
        recent_sells = [t for t in congress
                       if t.get("type", "").lower() in ("sale", "sell", "sale (full)", "sale (partial)")]
        if recent_sells:
            total_value = sum(t.get("amount", 0) for t in recent_sells)
            politicians = list(set(t.get("politician", "Unknown") for t in recent_sells))
            alarms.append(Alarm(
                channel="congress",
                severity=Severity.CAUTION,
                title=f"Congressional selling: {', '.join(politicians[:3])}",
                detail=f"{len(recent_sells)} congressional sale(s) totaling "
                       f"~${total_value:,.0f}. Politicians have access to classified "
                       f"briefings and committee information before the public.",
                metric_value=len(recent_sells),
                threshold=1,
            ))

    # ─── ALARM 8: Earnings Proximity ───
    if earnings_days is not None:
        if earnings_days <= 7:
            alarms.append(Alarm(
                channel="earnings",
                severity=Severity.CAUTION,
                title=f"Earnings in {earnings_days} days",
                detail="Earnings is a binary event. IV will be elevated, making options "
                       "expensive. Consider: (a) take profits before, (b) hold through "
                       "if thesis is strong, (c) hedge with puts if large position.",
                metric_value=earnings_days,
                threshold=7,
            ))
        elif earnings_days <= 14:
            alarms.append(Alarm(
                channel="earnings",
                severity=Severity.WATCH,
                title=f"Earnings approaching ({earnings_days} days)",
                detail="Start planning your earnings strategy. IV typically ramps "
                       "14 days before the event.",
                metric_value=earnings_days,
                threshold=14,
            ))

    # ─── ALARM 9: Dark Pool Activity ───
    if dark_pool in ("selling", "SELLING", "heavy_selling"):
        alarms.append(Alarm(
            channel="dark_pool",
            severity=Severity.CAUTION,
            title="Dark pool selling detected",
            detail="Large off-exchange sell prints detected. Institutions hide "
                   "their selling in dark pools to avoid moving the price. "
                   "This often precedes visible selling on the lit market.",
            metric_value=-1,
            threshold=0,
        ))

    # ─── REGIME DETECTION ───
    exit_alarms = sum(1 for a in alarms if a.severity == Severity.EXIT)
    caution_alarms = sum(1 for a in alarms if a.severity == Severity.CAUTION)
    watch_alarms = sum(1 for a in alarms if a.severity == Severity.WATCH)

    if order_flow > 0.3 and momentum > 0.2:
        regime = "ACCUMULATION"
        regime_detail = "Institutions are buying and momentum is positive. Favorable regime."
    elif order_flow < -0.3 and momentum < -0.2:
        regime = "DISTRIBUTION"
        regime_detail = "Institutions are selling and momentum is negative. Unfavorable regime."
    elif abs(momentum) > 0.4:
        regime = "TRENDING"
        regime_detail = f"{'Uptrend' if momentum > 0 else 'Downtrend'} in progress."
    else:
        regime = "RANGE-BOUND"
        regime_detail = "No strong directional bias. Price is consolidating."

    # ─── RECOMMENDATION ENGINE ───

    # Score from -10 (exit immediately) to +10 (add aggressively)
    score = 0

    # Exit alarms dominate
    score -= exit_alarms * 5
    score -= caution_alarms * 2
    score -= watch_alarms * 0.5

    # Positive signals
    if order_flow > 0.3:
        score += 2
    if momentum > 0.3:
        score += 1
    if vwap_position > 0:
        score += 1
    if vpin < 0.25:
        score += 1  # Clean flow = good
    if gex_regime in ("positive", "POSITIVE"):
        score += 1
    if relative_volume > 1.2 and order_flow > 0:
        score += 1  # High volume + buying = conviction

    # Social sentiment bonus/penalty
    if social:
        sentiment = social.get("sentiment_summary", {}).get("label", "neutral")
        if sentiment == "bullish":
            score += 0.5
        elif sentiment == "bearish":
            score -= 1

    # Map score to action
    if score <= -6:
        action = Action.EXIT
        headline = "EXIT POSITION — Multiple alarm triggers"
    elif score <= -3:
        action = Action.REDUCE
        headline = "REDUCE POSITION — Growing risk signals"
    elif score <= -1:
        action = Action.TRIM
        headline = "TRIM — Take some profits, reduce exposure"
    elif score <= 2:
        action = Action.HOLD
        headline = "HOLD — No action needed"
    elif score <= 5:
        action = Action.ADD_ON_DIP
        headline = "ADD ON DIP — Favorable conditions to accumulate"
    else:
        action = Action.STRONG_BUY
        headline = "STRONG BUY — Exceptional entry conditions"

    # Build reasoning
    reasons = []
    if exit_alarms > 0:
        reasons.append(f"{exit_alarms} critical alarm(s) firing")
    if caution_alarms > 0:
        reasons.append(f"{caution_alarms} caution signal(s)")
    if order_flow > 0.3:
        reasons.append("institutional buying detected")
    elif order_flow < -0.3:
        reasons.append("institutional selling detected")
    if momentum > 0.3:
        reasons.append("positive momentum")
    elif momentum < -0.3:
        reasons.append("momentum breaking down")
    if vpin > 0.5:
        reasons.append(f"elevated informed flow (VPIN {vpin:.2f})")
    reasons.append(f"regime: {regime.lower()}")

    reasoning = ". ".join(reasons).capitalize() + "."

    # Key price levels
    levels = {}
    if position.avg_cost > 0:
        levels["avg_cost"] = position.avg_cost
        levels["breakeven"] = position.avg_cost
        levels["stop_loss"] = position.avg_cost * 0.95  # 5% stop
        levels["take_profit"] = position.avg_cost * 1.10  # 10% target
    if position.current_price > 0:
        levels["current"] = position.current_price
        # VWAP-based levels
        if vwap_position != 0:
            vwap_price = position.current_price / (1 + vwap_position / 100)
            levels["vwap"] = vwap_price

    # What would change this advice
    if action in (Action.EXIT, Action.REDUCE):
        next_trigger = "Reassess if order flow turns positive for 2+ hours or VPIN drops below 0.3"
    elif action in (Action.HOLD, Action.TRIM):
        next_trigger = "Reassess if VPIN spikes above threshold, momentum collapses, or earnings within 7 days"
    else:
        next_trigger = "Reassess if order flow turns negative or VPIN exceeds threshold"

    return PositionAdvice(
        symbol=symbol,
        action=action,
        confidence=min(1.0, abs(score) / 10),
        shares=position.shares,
        avg_cost=position.avg_cost,
        current_price=position.current_price,
        pnl_pct=position.pnl_pct,
        pnl_dollars=position.pnl_dollars,
        regime=regime,
        regime_detail=regime_detail,
        alarms=[{
            "channel": a.channel,
            "severity": a.severity.value,
            "title": a.title,
            "detail": a.detail,
            "value": round(a.metric_value, 3),
            "threshold": round(a.threshold, 3),
        } for a in alarms],
        alarm_count_by_severity={
            "exit": exit_alarms,
            "caution": caution_alarms,
            "watch": watch_alarms,
        },
        headline=headline,
        reasoning=reasoning,
        levels=levels,
        next_check_trigger=next_trigger,
    )
