"""
Session Monitor — Phase-Aware Auto-Research Loop

Encodes the experienced trader's workflow into the system:
- Pre-market: set the regime (GEX, VIX, gap)
- Noise window (9:30-9:44): watch VPIN/delta/volume, don't act
- First signal (9:45-10:00): composite score becomes actionable
- Morning (10:00-11:30): full model suite, primary trading window
- Midday (11:30-14:00): reduced alerts, only extremes
- Power hour (14:00-15:30): institutional positioning
- Close (15:30-16:00): end-of-day flows
- After hours: session summary

Each phase adjusts which signals are prioritized and what
the system tells the user to watch. Narratives are plain English.
"""

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from enum import Enum
from typing import Optional

from .alerts.confluence import (
    _score_flow, _score_options, _score_technical,
    _score_social, _score_fundamental,
)
from .alerts.trade_plan import compute_trade_plan, estimate_atr


# ── Timezone: US Eastern ──────────────────────────────────────────────

ET = timezone(timedelta(hours=-4))  # EDT; switch to -5 for EST


class Phase(str, Enum):
    PRE_MARKET = "PRE_MARKET"
    NOISE = "NOISE"
    FIRST_SIGNAL = "FIRST_SIGNAL"
    MORNING = "MORNING"
    MIDDAY = "MIDDAY"
    POWER_HOUR = "POWER_HOUR"
    CLOSE = "CLOSE"
    AFTER_HOURS = "AFTER_HOURS"


# (hour, minute) boundaries in ET — end time is exclusive
PHASE_SCHEDULE = [
    (Phase.PRE_MARKET,   (4, 0),   (9, 30)),
    (Phase.NOISE,        (9, 30),  (9, 45)),
    (Phase.FIRST_SIGNAL, (9, 45),  (10, 0)),
    (Phase.MORNING,      (10, 0),  (11, 30)),
    (Phase.MIDDAY,       (11, 30), (14, 0)),
    (Phase.POWER_HOUR,   (14, 0),  (15, 30)),
    (Phase.CLOSE,        (15, 30), (16, 0)),
    (Phase.AFTER_HOURS,  (16, 0),  (23, 59)),
]

PHASE_LABELS = {
    Phase.PRE_MARKET:   "Pre-Market",
    Phase.NOISE:        "Noise Window",
    Phase.FIRST_SIGNAL: "First Signal",
    Phase.MORNING:      "Morning Session",
    Phase.MIDDAY:       "Midday",
    Phase.POWER_HOUR:   "Power Hour",
    Phase.CLOSE:        "Closing",
    Phase.AFTER_HOURS:  "After Hours",
}

PHASE_DESCRIPTIONS_DEFAULT = {
    Phase.PRE_MARKET:   "Set today's regime. Check GEX, VIX, and overnight gap before open.",
    Phase.NOISE:        "First 15 minutes are noise — retail orders, overnight dumps, algo repricing. Watch, don't act.",
    Phase.FIRST_SIGNAL: "Noise settled. Composite signal score is now actionable. Look for 8+ or 2-.",
    Phase.MORNING:      "Primary trading window. Full model suite active. Confluence alerts are highest conviction here.",
    Phase.MIDDAY:       "Low-conviction window. Only extreme signals (9+ score, VPIN >0.8) are worth attention.",
    Phase.POWER_HOUR:   "Institutional positioning. Watch dark pool prints and order flow shifts for end-of-day direction.",
    Phase.CLOSE:        "End-of-day flows. Watch for MOC imbalance and final delta direction.",
    Phase.AFTER_HOURS:  "Market closed. Review session signals, hit rate, and trade plan outcomes.",
}

# Keep backward compat reference
PHASE_DESCRIPTIONS = PHASE_DESCRIPTIONS_DEFAULT


# ── Market Scenario Classifier ────────────────────────────────────────

class MarketScenario(str, Enum):
    """Compound market scenarios derived from GEX + VIX + gap + flow."""
    CALM_PIN = "CALM_PIN"               # +GEX, low VIX, small gap — boring grind, fades work
    CALM_TREND = "CALM_TREND"           # -GEX, low VIX — gentle trend, momentum plays
    VOLATILE_PIN = "VOLATILE_PIN"       # +GEX, high VIX — whipsaw, wide range but mean-reverting
    VOLATILE_TREND = "VOLATILE_TREND"   # -GEX, high VIX — fast moves, don't fight the trend
    CRISIS = "CRISIS"                   # VIX >35 — all bets off, capital preservation
    GAP_AND_GO = "GAP_AND_GO"          # -GEX, big gap, momentum confirms — gap extends
    GAP_FADE = "GAP_FADE"              # +GEX, big gap — gap fills, mean reversion plays
    INFORMED_FLOW = "INFORMED_FLOW"     # VPIN >0.6 — someone knows something, watch direction
    CHOP = "CHOP"                       # mixed signals, no clear direction — reduce size or sit out
    SQUEEZE = "SQUEEZE"                 # high short interest + bullish flow — short squeeze potential


def classify_scenario(
    gex_regime: str, vix: float, gap_pct: float,
    vpin: float, momentum: str, short_interest: float = 0,
    ofi_trend: str = "BALANCED",
) -> MarketScenario:
    """Classify the current market into a compound scenario."""
    # Crisis overrides everything
    if vix > 35:
        return MarketScenario.CRISIS

    # Informed flow is a special state
    if vpin > 0.6:
        return MarketScenario.INFORMED_FLOW

    # Short squeeze detection
    if short_interest > 15 and ofi_trend == "ACCUMULATING" and gex_regime == "NEGATIVE":
        return MarketScenario.SQUEEZE

    is_positive_gex = gex_regime == "POSITIVE"
    is_high_vix = vix > 25
    is_big_gap = abs(gap_pct) > 0.8
    has_momentum = momentum in ("STRONG_UP", "STRONG_DOWN", "UP", "DOWN")

    # Gap scenarios
    if is_big_gap:
        if is_positive_gex:
            return MarketScenario.GAP_FADE
        else:
            if has_momentum:
                return MarketScenario.GAP_AND_GO
            return MarketScenario.VOLATILE_TREND

    # Volatility matrix
    if is_positive_gex and is_high_vix:
        return MarketScenario.VOLATILE_PIN
    if not is_positive_gex and is_high_vix:
        return MarketScenario.VOLATILE_TREND
    if is_positive_gex and not is_high_vix:
        return MarketScenario.CALM_PIN
    if not is_positive_gex and not is_high_vix:
        if has_momentum:
            return MarketScenario.CALM_TREND
        return MarketScenario.CHOP

    return MarketScenario.CHOP


SCENARIO_LABELS = {
    MarketScenario.CALM_PIN:        "Calm Pin",
    MarketScenario.CALM_TREND:      "Calm Trend",
    MarketScenario.VOLATILE_PIN:    "Volatile Pin",
    MarketScenario.VOLATILE_TREND:  "Volatile Trend",
    MarketScenario.CRISIS:          "Crisis Mode",
    MarketScenario.GAP_AND_GO:      "Gap & Go",
    MarketScenario.GAP_FADE:        "Gap Fade",
    MarketScenario.INFORMED_FLOW:   "Informed Flow",
    MarketScenario.CHOP:            "Choppy / Mixed",
    MarketScenario.SQUEEZE:         "Squeeze Setup",
}

# What each scenario means for the user — plain English
SCENARIO_PLAYBOOK = {
    MarketScenario.CALM_PIN: {
        "description": "Stable, low-fear market — big players are keeping price in a tight range. Dips bounce back and rallies pull back. Range-bound day.",
        "do": "Buy dips near the bottom of the range, sell near the top. Tight stops. Take profits early — breakouts will fail.",
        "dont": "Don't chase breakouts — they'll get sold back down. Don't expect a strong trend to develop.",
        "watch": "Smart money activity (VPIN) for early warning if the range is about to break.",
        "risk_level": "LOW",
    },
    MarketScenario.CALM_TREND: {
        "description": "Trending day with manageable risk — moves keep going in one direction. Big players are amplifying the trend rather than fighting it.",
        "do": "Trade with the trend. Buy dips in uptrends, sell rips in downtrends. Let winners run longer than usual.",
        "dont": "Don't bet against the trend — the big players are pushing it further. Don't expect snap-backs.",
        "watch": "Net buying/selling pressure for trend confirmation. Institutional dark pool prints for where the big money is going.",
        "risk_level": "MODERATE",
    },
    MarketScenario.VOLATILE_PIN: {
        "description": "Wide swings that ultimately snap back — scary intraday moves, but the market keeps returning to center. Whipsaw territory.",
        "do": "Buy extreme dips, sell extreme rips — but use wider stops than normal. Scale in gradually, don't go full size at once.",
        "dont": "Don't use tight stops — the swings will shake you out. Don't panic at big intraday drops if the snapback pattern is holding.",
        "watch": "How stretched price is from its average (oversold/overbought). Order book depth for short-term direction.",
        "risk_level": "HIGH",
    },
    MarketScenario.VOLATILE_TREND: {
        "description": "Fast, violent moves that keep going. The most dangerous environment — big players amplify moves in a fearful market. Size down.",
        "do": "Trade small. Only act on the strongest signals (4+ categories aligned). Set hard stop losses before entering.",
        "dont": "Don't try to catch a falling knife. Don't use large position sizes. Exit immediately if smart money flow spikes.",
        "watch": "Smart money activity is your lifeline — any spike above 0.7 means get out now. Dark pool for capitulation.",
        "risk_level": "VERY HIGH",
    },
    MarketScenario.CRISIS: {
        "description": "Market fear above 35 — panic selling, everything drops together, normal signals break down. Protect your capital first.",
        "do": "Reduce positions to minimum. Cash is a valid position. If trading at all, only follow smart money flow and institutional dark pool.",
        "dont": "Don't trust normal signals — correlations break in panic. Don't try to buy the bottom without clear institutional buying.",
        "watch": "Fear levels for exhaustion signs. Dark pool for institutional accumulation — that's how you spot the real bottom.",
        "risk_level": "EXTREME",
    },
    MarketScenario.GAP_AND_GO: {
        "description": "Big overnight gap with momentum confirming — the gap will likely extend through the day. The big players are pushing in the gap direction.",
        "do": "Trade in the gap direction. Wait for the first pullback to the average price (VWAP) — that's your entry. Let it run.",
        "dont": "Don't bet against the gap — the big players are amplifying it. Don't wait for it to fully retrace.",
        "watch": "Volume — high volume confirms the gap is real. Average price (VWAP) as your support/resistance.",
        "risk_level": "MODERATE",
    },
    MarketScenario.GAP_FADE: {
        "description": "Big overnight gap but the big players are pulling price back. The gap will likely fill — price heads back toward yesterday's close.",
        "do": "Trade against the gap — buy if it gapped down, sell if it gapped up. Wait for momentum to stall first, then enter.",
        "dont": "Don't fade immediately — wait for the 15min noise to settle. If smart money flow spikes, the gap may be real — don't fight it.",
        "watch": "Smart money activity — if VPIN spikes above 0.6, informed traders agree with the gap and it probably won't fill.",
        "risk_level": "MODERATE",
    },
    MarketScenario.INFORMED_FLOW: {
        "description": "Smart money is active — someone with inside knowledge is trading. This overrides all other signals. Follow their direction.",
        "do": "Check net buying/selling pressure. If it's building positive, smart money is buying — follow them. If negative, they're selling — get out of longs.",
        "dont": "Don't trade against smart money. Don't ignore this signal — it detects insider activity before the price moves.",
        "watch": "Net buying/selling direction is everything right now. Cross-check with institutional dark pool prints and news.",
        "risk_level": "HIGH",
    },
    MarketScenario.CHOP: {
        "description": "No clear direction — signals are mixed and the market hasn't decided. Forcing trades here loses money.",
        "do": "Reduce position size or sit out entirely. Wait for 3+ signal categories to align before entering.",
        "dont": "Don't force trades in choppy markets — win rate drops significantly. Don't over-interpret small moves as signals.",
        "watch": "The confluence dots — wait for 3+ to light up in one direction. Smart money flow for any sudden shift.",
        "risk_level": "LOW (because you shouldn't be trading)",
    },
    MarketScenario.SQUEEZE: {
        "description": "High short interest with buying pressure building — short squeeze potential. Shorts are trapped and the big players are pushing price up.",
        "do": "Watch for the trigger — a break above resistance with 3x+ normal volume. If it fires, the move up can be explosive.",
        "dont": "Don't short this setup. Don't chase after the squeeze has already run — you'll buy the top.",
        "watch": "Short interest trend + volume. A volume spike 3x+ with net buying pressure is the trigger.",
        "risk_level": "HIGH (explosive moves both ways)",
    },
}


def _get_phase_description(phase: Phase, scenario: MarketScenario) -> str:
    """Generate phase description adapted to the current market scenario."""
    playbook = SCENARIO_PLAYBOOK.get(scenario, {})
    base = PHASE_DESCRIPTIONS_DEFAULT.get(phase, "")

    if phase == Phase.PRE_MARKET:
        return f"Today looks like a **{SCENARIO_LABELS[scenario]}** setup. {playbook.get('description', base)}"

    if phase == Phase.NOISE:
        if scenario == MarketScenario.CRISIS:
            return "Crisis regime — the open will be violent. Watch for circuit breakers. Do not trade the first 15 minutes."
        if scenario == MarketScenario.GAP_AND_GO:
            return "Big gap with momentum — the first 15min will tell you if this is real. Watch volume and smart money flow, not price."
        if scenario == MarketScenario.GAP_FADE:
            return "Gap open — noise window is critical. If smart money flow stays clean and momentum stalls, the gap will likely fade."
        if scenario == MarketScenario.INFORMED_FLOW:
            return "Smart money detected pre-market. The noise window may be shorter — informed traders are already positioned."
        return base

    if phase == Phase.FIRST_SIGNAL:
        if scenario in (MarketScenario.CRISIS, MarketScenario.VOLATILE_TREND):
            return "Noise settled but this is a high-vol regime. Only act on 4+ category confluence. Signal score needs to be extreme (9+ or 1-)."
        if scenario == MarketScenario.CHOP:
            return "Noise settled but signals are mixed. Wait for clarity — don't force a read in chop."
        return f"Noise settled. {playbook.get('do', 'Look for confluence.')}"

    if phase == Phase.MORNING:
        return f"Primary window — {SCENARIO_LABELS[scenario]} regime. {playbook.get('do', base)}"

    if phase == Phase.MIDDAY:
        if scenario in (MarketScenario.CRISIS, MarketScenario.VOLATILE_TREND):
            return "Midday in high-vol — moves can still be violent. Stay alert. Normal midday rules don't apply in crisis."
        if scenario == MarketScenario.CALM_PIN:
            return "Midday grind — price is pinned. Low conviction. Wait for power hour institutional flow or sit out."
        return base

    if phase == Phase.POWER_HOUR:
        if scenario == MarketScenario.CRISIS:
            return "Power hour in crisis — watch for capitulation prints or institutional buying. Dark pool is the signal."
        if scenario in (MarketScenario.VOLATILE_TREND, MarketScenario.CALM_TREND):
            return "Power hour — institutional positioning will confirm or reverse the day's trend. Watch dark pool and order flow."
        return base

    if phase == Phase.CLOSE:
        return base

    if phase == Phase.AFTER_HOURS:
        return base

    return base


# ── Conflict Detection ────────────────────────────────────────────────

def _detect_conflicts(scores: dict, gex_regime: str, momentum: str, vpin: float) -> list[str]:
    """Detect when signals are fighting each other — this is often the most important information."""
    conflicts = []

    # Stability says revert but momentum says trend
    if gex_regime == "POSITIVE" and momentum in ("STRONG_UP", "STRONG_DOWN"):
        conflicts.append(
            f"Market structure says 'snap back' but momentum is {momentum.replace('_', ' ').lower()} — "
            "the range may be breaking. Watch for a regime shift."
        )

    # Structure says trend but price is pinned
    if gex_regime == "NEGATIVE" and momentum == "FLAT":
        conflicts.append(
            "Market structure favors big moves but price is flat — "
            "the market is coiling. Expect a sharp move when it breaks."
        )

    # Flow and momentum disagree
    flow_score = scores.get('Flow', 0)
    mom_score = scores.get('Momentum', 0)
    if flow_score != 0 and mom_score != 0 and flow_score != mom_score:
        flow_dir = "bullish" if flow_score > 0 else "bearish"
        mom_dir = "bullish" if mom_score > 0 else "bearish"
        conflicts.append(
            f"Flow is {flow_dir} but momentum is {mom_dir} — "
            "divergence between order flow and price. Flow usually leads."
        )

    # VPIN high but flow looks clean (hidden informed trading)
    if vpin > 0.5 and flow_score == 0:
        conflicts.append(
            f"VPIN is elevated ({vpin:.2f}) but flow looks neutral — "
            "informed traders may be masking direction. Stay cautious."
        )

    # Stability and momentum disagree
    opt_score = scores.get('Stability', 0)
    if opt_score != 0 and mom_score != 0 and opt_score != mom_score:
        opt_dir = "stable/bullish" if opt_score > 0 else "volatile/bearish"
        conflicts.append(
            f"Market structure says {opt_dir} but momentum disagrees — "
            "watch for a reversal. Structure often leads price."
        )

    return conflicts

# Minimum signal score to fire an alert in each phase
PHASE_ALERT_THRESHOLD = {
    Phase.PRE_MARKET:   99,    # no alerts pre-market
    Phase.NOISE:        99,    # no alerts during noise
    Phase.FIRST_SIGNAL: 7.5,   # slightly relaxed — first read
    Phase.MORNING:      7.0,   # primary window
    Phase.MIDDAY:       9.0,   # only extremes
    Phase.POWER_HOUR:   7.5,
    Phase.CLOSE:        8.0,
    Phase.AFTER_HOURS:  99,
}

# Minimum confluence categories to fire in each phase
PHASE_CONFLUENCE_MIN = {
    Phase.PRE_MARKET:   99,
    Phase.NOISE:        99,
    Phase.FIRST_SIGNAL: 3,
    Phase.MORNING:      3,
    Phase.MIDDAY:       4,   # need stronger agreement midday
    Phase.POWER_HOUR:   3,
    Phase.CLOSE:        4,
    Phase.AFTER_HOURS:  99,
}


# ── Narrative Templates ───────────────────────────────────────────────

def _narrate_flow(vpin: float, ofi_trend: str, book_imbalance: float) -> str:
    if vpin < 0.3:
        vpin_part = f"VPIN {vpin:.2f} — clean, no informed flow detected"
    elif vpin < 0.5:
        vpin_part = f"VPIN {vpin:.2f} — moderate activity, watching for changes"
    elif vpin < 0.7:
        vpin_part = f"VPIN {vpin:.2f} — elevated, some informed trading present"
    else:
        vpin_part = f"VPIN {vpin:.2f} — toxic flow, informed traders are active"

    if ofi_trend == "ACCUMULATING":
        flow_part = "Net buying pressure building"
    elif ofi_trend == "DISTRIBUTING":
        flow_part = "Net selling pressure building"
    else:
        flow_part = "Balanced order flow"

    if book_imbalance > 0.65:
        book_part = f"bids outweigh asks {book_imbalance:.1f}:1"
    elif book_imbalance < 0.35:
        book_part = f"asks outweigh bids {(1-book_imbalance):.1f}:1"
    else:
        book_part = "book balanced"

    return f"{vpin_part}. {flow_part}, {book_part}."


def _narrate_options(gex_regime: str, flip_strike: float, iv_percentile: float, put_call: float) -> str:
    """Narrate the options-derived signals in plain English for stock traders."""
    if gex_regime == "POSITIVE":
        gex_part = f"Stable — big players cushioning dips near ${flip_strike:.0f}, price tends to snap back"
    else:
        gex_part = f"Volatile — big players amplifying moves past ${flip_strike:.0f}, expect bigger swings"

    if iv_percentile < 0.25:
        iv_part = "low expected volatility — market expects calm"
    elif iv_percentile > 0.75:
        iv_part = "high expected volatility — market expects big moves ahead"
    else:
        iv_part = "normal expected volatility"

    if put_call > 1.2:
        pc_label = "heavy hedging (fear) — contrarian bullish signal"
    elif put_call < 0.7:
        pc_label = "almost no hedging (complacent) — watch for surprise drops"
    else:
        pc_label = "normal hedging levels"

    return f"{gex_part}. {iv_part.capitalize()}, {pc_label}."


def _narrate_momentum(mom_signal: str, mr_signal: str, vwap_pos: str) -> str:
    mom_map = {
        "STRONG_UP": "Strong uptrend on multiple timeframes",
        "UP": "Momentum positive on 5m and 15m",
        "FLAT": "No clear momentum direction",
        "DOWN": "Momentum negative on 5m and 15m",
        "STRONG_DOWN": "Strong downtrend on multiple timeframes",
    }
    mom_part = mom_map.get(mom_signal, f"Momentum: {mom_signal}")

    if vwap_pos == "ABOVE":
        vwap_part = "price above VWAP (bullish positioning)"
    elif vwap_pos == "BELOW":
        vwap_part = "price below VWAP (bearish positioning)"
    else:
        vwap_part = "price at VWAP"

    mr_part = ""
    if mr_signal in ("OVERSOLD", "STRONGLY_OVERSOLD"):
        mr_part = " — oversold, mean reversion bounce possible"
    elif mr_signal in ("OVERBOUGHT", "STRONGLY_OVERBOUGHT"):
        mr_part = " — overbought, pullback possible"

    return f"{mom_part}, {vwap_part}{mr_part}."


def _narrate_social(volume_level: str, sentiment: str) -> str:
    if volume_level in ("HIGH", "EXTREME", "VIRAL"):
        return f"Social volume {volume_level.lower()} — sentiment {sentiment.lower()}. Unusual chatter detected."
    if volume_level == "ELEVATED":
        return f"Social volume elevated — sentiment {sentiment.lower()}."
    return "Normal social volume — no unusual chatter."


def _narrate_congress(congress: list) -> str:
    if not congress:
        return "No recent congressional trades for this ticker."
    buys = sum(1 for t in congress if 'BUY' in str(t.get('type', t.get('transaction_type', ''))).upper()
               or 'PURCHASE' in str(t.get('type', t.get('transaction_type', ''))).upper())
    sells = len(congress) - buys
    if buys > sells:
        return f"Congress net buying ({buys} buys, {sells} sells in 30 days)."
    elif sells > buys:
        return f"Congress net selling ({sells} sells, {buys} buys in 30 days)."
    return f"Congress mixed ({buys} buys, {sells} sells in 30 days)."


# ── Risk Narrative ────────────────────────────────────────────────────

def _narrate_risk(
    vpin: float, dark_pool_alert: bool, dark_pool_side: str,
    short_interest: float = 0, confluence_direction: str = "NEUTRAL",
    ofi_trend: str = "BALANCED",
) -> str:
    parts = []

    # VPIN narrative is direction-aware
    if vpin > 0.7:
        if ofi_trend == "DISTRIBUTING":
            parts.append(f"VPIN {vpin:.2f} — informed sellers active. Exit signal for longs, confirms short thesis.")
        elif ofi_trend == "ACCUMULATING":
            parts.append(f"VPIN {vpin:.2f} — informed buyers active. Exit signal for shorts, confirms long thesis.")
        else:
            parts.append(f"VPIN {vpin:.2f} — informed flow active, direction unclear. Reduce exposure until delta confirms.")
    elif vpin > 0.5:
        parts.append(f"VPIN {vpin:.2f} — watch for further spike above 0.7")
    else:
        parts.append(f"VPIN {vpin:.2f} — clean")

    if dark_pool_alert:
        if dark_pool_side == "BUY":
            parts.append("Dark pool accumulation detected — institutions buying quietly")
        elif dark_pool_side == "SELL":
            parts.append("Dark pool distribution detected — institutions selling quietly")
        else:
            parts.append(f"Dark pool activity detected ({dark_pool_side} side)")
    else:
        parts.append("No unusual dark pool activity")

    if short_interest > 15:
        parts.append(f"Short interest {short_interest:.1f}% — high, squeeze risk if price moves up")
    elif short_interest > 10:
        parts.append(f"Short interest {short_interest:.1f}% — elevated")
    elif short_interest > 0:
        parts.append(f"Short interest {short_interest:.1f}% — low")

    return ". ".join(parts) + "."


# ── Regime Narrative ──────────────────────────────────────────────────

def _narrate_regime(gex_regime: str, vix: float, vix_regime: str, gap_pct: float) -> str:
    if gex_regime == "POSITIVE":
        gex_part = "Stable day — dips tend to bounce back, rallies tend to pull back"
    else:
        gex_part = "Trending day — moves tend to keep going, don't fight the direction"

    if vix < 15:
        vix_part = f"VIX {vix:.1f} — calm, tight ranges expected"
    elif vix < 25:
        vix_part = f"VIX {vix:.1f} — normal volatility"
    elif vix < 35:
        vix_part = f"VIX {vix:.1f} — elevated fear, wider swings"
    else:
        vix_part = f"VIX {vix:.1f} — panic, extreme moves possible"

    if abs(gap_pct) < 0.2:
        gap_part = "flat open"
    elif gap_pct > 0:
        gap_part = f"+{gap_pct:.1f}% gap up"
    else:
        gap_part = f"{gap_pct:.1f}% gap down"

    return f"{gex_part}. {vix_part}. {gap_part}."


# ── Session State ─────────────────────────────────────────────────────

@dataclass
class CategoryState:
    name: str
    aligned: bool
    direction: int        # -1, 0, +1
    narrative: str

@dataclass
class SessionState:
    """Snapshot emitted each tick to dashboard + Discord."""

    # Phase
    phase: str = "PRE_MARKET"
    phase_label: str = "Pre-Market"
    phase_description: str = ""
    phase_end_et: str = "09:30"
    minutes_remaining: int = 0

    # Regime + Scenario
    gex_regime: str = "POSITIVE"
    gex_narrative: str = ""
    flip_strike: float = 0.0
    vix: float = 0.0
    vix_regime: str = "NORMAL"
    gap_pct: float = 0.0
    regime_narrative: str = ""
    scenario: str = "CHOP"
    scenario_label: str = "Choppy / Mixed"
    playbook_do: str = ""
    playbook_dont: str = ""
    playbook_watch: str = ""
    risk_level: str = "LOW"
    conflicts: list = field(default_factory=list)  # List[str] — signal disagreements

    # Confluence
    aligned_count: int = 0
    total_categories: int = 5
    confluence_direction: str = "NEUTRAL"
    conviction: str = "LOW"
    categories: list = field(default_factory=list)  # List[CategoryState as dict]
    confluence_fired: bool = False

    # Trade plan (only when confluence fires)
    trade_plan: Optional[dict] = None

    # Signal score
    signal_score: float = 5.0
    signal_direction: str = "NEUTRAL"

    # Risk
    vpin: float = 0.0
    vpin_danger: bool = False
    vpin_spike: bool = False  # true when VPIN jumped >0.2 in one tick
    dark_pool_alert: bool = False
    dark_pool_side: str = "MIXED"
    short_interest: float = 0.0
    risk_narrative: str = ""

    # Summary narrative
    narrative: str = ""

    # Events this tick
    events: list = field(default_factory=list)  # phase_change, confluence, vpin_spike, etc.

    def to_dict(self) -> dict:
        return {
            "phase": self.phase,
            "phase_label": self.phase_label,
            "phase_description": self.phase_description,
            "phase_end_et": self.phase_end_et,
            "minutes_remaining": self.minutes_remaining,
            "regime": {
                "gex": self.gex_regime,
                "gex_narrative": self.gex_narrative,
                "flip_strike": self.flip_strike,
                "vix": self.vix,
                "vix_regime": self.vix_regime,
                "gap_pct": self.gap_pct,
                "narrative": self.regime_narrative,
            },
            "scenario": self.scenario,
            "scenario_label": self.scenario_label,
            "playbook": {
                "do": self.playbook_do,
                "dont": self.playbook_dont,
                "watch": self.playbook_watch,
                "risk_level": self.risk_level,
            },
            "conflicts": self.conflicts,
            "confluence": {
                "aligned": self.aligned_count,
                "total": self.total_categories,
                "direction": self.confluence_direction,
                "conviction": self.conviction,
                "fired": self.confluence_fired,
                "categories": self.categories,
            },
            "trade_plan": self.trade_plan,
            "signal_score": self.signal_score,
            "signal_direction": self.signal_direction,
            "risk": {
                "vpin": self.vpin,
                "vpin_danger": self.vpin_danger,
                "vpin_spike": self.vpin_spike,
                "dark_pool_alert": self.dark_pool_alert,
                "dark_pool_side": self.dark_pool_side,
                "short_interest": self.short_interest,
                "narrative": self.risk_narrative,
            },
            "narrative": self.narrative,
            "events": self.events,
            "disclaimer": "Research signal for educational purposes only. Not financial advice.",
        }


# ── Session History ───────────────────────────────────────────────────

@dataclass
class SessionEvent:
    timestamp: str
    event_type: str  # phase_change, confluence, vpin_spike, regime_shift
    phase: str
    detail: str


# ── Main Monitor ──────────────────────────────────────────────────────

class SessionMonitor:
    """Phase-aware auto-research loop.

    Call evaluate() on each engine tick. Returns a SessionState snapshot
    with phase context, confluence narratives, risk flags, and events.
    """

    def __init__(self):
        self._last_phase: Optional[Phase] = None
        self._last_vpin: float = 0.0
        self._last_gex_regime: str = ""
        self._prior_close: Optional[float] = None
        self._history: list[SessionEvent] = []
        self._confluence_cooldown: float = 0  # unix timestamp
        self._day_signals: list[dict] = []  # signals fired today

    def set_prior_close(self, price: float):
        """Set yesterday's close for gap calculation."""
        self._prior_close = price

    def get_current_phase(self, now: Optional[datetime] = None) -> tuple[Phase, str, int]:
        """Determine current trading phase from ET clock.

        Returns (phase, end_time_str, minutes_remaining).
        """
        if now is None:
            now = datetime.now(ET)

        current_minutes = now.hour * 60 + now.minute

        for phase, (start_h, start_m), (end_h, end_m) in PHASE_SCHEDULE:
            start = start_h * 60 + start_m
            end = end_h * 60 + end_m
            if start <= current_minutes < end:
                remaining = end - current_minutes
                end_str = f"{end_h:02d}:{end_m:02d}"
                return phase, end_str, remaining

        return Phase.AFTER_HOURS, "23:59", 0

    def evaluate(
        self,
        engine_state,
        social: Optional[dict] = None,
        congress: Optional[list] = None,
        short_interest: float = 0.0,
    ) -> SessionState:
        """Main tick evaluation. Returns full session state snapshot.

        Args:
            engine_state: EngineState from the engine tick loop.
            social: Optional social volume/sentiment dict.
            congress: Optional list of congressional trades.
            short_interest: Short interest percentage (0-100).
        """
        now = datetime.now(ET)
        phase, phase_end, minutes_remaining = self.get_current_phase(now)
        events = []

        # Phase transition detection
        if self._last_phase is not None and phase != self._last_phase:
            events.append({
                "type": "phase_change",
                "from": self._last_phase.value,
                "to": phase.value,
                "label": PHASE_LABELS[phase],
                "description": PHASE_DESCRIPTIONS[phase],
            })
            self._history.append(SessionEvent(
                timestamp=now.isoformat(),
                event_type="phase_change",
                phase=phase.value,
                detail=f"{PHASE_LABELS[self._last_phase]} -> {PHASE_LABELS[phase]}",
            ))
        self._last_phase = phase

        s = engine_state  # shorthand

        # Gap calculation
        gap_pct = 0.0
        if self._prior_close and self._prior_close > 0:
            gap_pct = ((s.mid_price - self._prior_close) / self._prior_close) * 100

        # ── Scenario classification ────────────────────────────────
        scenario = classify_scenario(
            s.gex_regime, s.vix_current, gap_pct,
            s.vpin, s.momentum_signal, short_interest, s.ofi_trend,
        )
        playbook = SCENARIO_PLAYBOOK.get(scenario, {})

        # ── Regime context ────────────────────────────────────────
        gex_narrative = _narrate_options(
            s.gex_regime, s.gex_flip_strike, s.iv_percentile, s.put_call_ratio,
        )
        regime_narrative = _narrate_regime(
            s.gex_regime, s.vix_current, s.vix_regime, gap_pct,
        )

        # Phase description adapts to scenario
        phase_description = _get_phase_description(phase, scenario)

        # Regime shift detection
        if self._last_gex_regime and self._last_gex_regime != s.gex_regime:
            events.append({
                "type": "regime_shift",
                "from": self._last_gex_regime,
                "to": s.gex_regime,
                "detail": f"GEX regime flipped from {self._last_gex_regime} to {s.gex_regime}",
            })
            self._history.append(SessionEvent(
                timestamp=now.isoformat(),
                event_type="regime_shift",
                phase=phase.value,
                detail=f"GEX: {self._last_gex_regime} -> {s.gex_regime}",
            ))
        self._last_gex_regime = s.gex_regime

        # ── Confluence scoring ────────────────────────────────────
        metrics = {
            'vpin': s.vpin,
            'order_flow': {'buy_ratio': s.ofi_buy_ratio},
            'book_imbalance': s.book_imbalance,
            'gex': {'regime': s.gex_regime},
            'iv_percentile': s.iv_percentile,
            'put_call_ratio': s.put_call_ratio,
            'momentum': s.momentum_signal,
            'mean_reversion': s.z_score,
            'vwap': {'price_vs_vwap': s.price_vs_vwap},
        }

        scores = {
            'Flow': _score_flow(metrics),
            'Stability': _score_options(metrics),
            'Momentum': _score_technical(metrics),
            'Social': _score_social(social),
            'Congress': _score_fundamental(congress),
        }

        # Build category narratives (plain English, no options jargon)
        flow_narrative = _narrate_flow(s.vpin, s.ofi_trend, s.book_imbalance)
        stability_narrative = _narrate_options(
            s.gex_regime, s.gex_flip_strike, s.iv_percentile, s.put_call_ratio,
        )
        momentum_narrative = _narrate_momentum(
            s.momentum_signal, s.mean_rev_signal, s.price_vs_vwap,
        )
        social_narrative = _narrate_social(
            social.get('volume_level', 'NORMAL') if social else 'NORMAL',
            social.get('sentiment', 'NEUTRAL') if social else 'NEUTRAL',
        )
        congress_narrative = _narrate_congress(congress or [])

        narratives = {
            'Flow': flow_narrative,
            'Stability': stability_narrative,
            'Momentum': momentum_narrative,
            'Social': social_narrative,
            'Congress': congress_narrative,
        }

        # Count alignment
        bullish = [n for n, sc in scores.items() if sc == 1]
        bearish = [n for n, sc in scores.items() if sc == -1]
        bull_count = len(bullish)
        bear_count = len(bearish)

        if bull_count >= bear_count and bull_count >= 2:
            direction = "BULLISH"
            aligned_count = bull_count
        elif bear_count > bull_count and bear_count >= 2:
            direction = "BEARISH"
            aligned_count = bear_count
        else:
            direction = "NEUTRAL"
            aligned_count = 0

        categories = []
        for name in ['Flow', 'Stability', 'Momentum', 'Social', 'Congress']:
            sc = scores[name]
            is_aligned = (direction == "BULLISH" and sc == 1) or \
                         (direction == "BEARISH" and sc == -1)
            categories.append({
                "name": name,
                "aligned": is_aligned,
                "direction": sc,
                "narrative": narratives[name],
            })

        # Conviction
        if aligned_count >= 4:
            conviction = "HIGH"
        elif aligned_count >= 3:
            conviction = "MEDIUM"
        else:
            conviction = "LOW"

        # Confluence alert (phase-gated)
        confluence_min = PHASE_CONFLUENCE_MIN.get(phase, 99)
        confluence_fired = False
        trade_plan = None
        cooldown_ok = time.time() - self._confluence_cooldown > 1800  # 30 min cooldown

        if aligned_count >= confluence_min and cooldown_ok:
            confluence_fired = True
            self._confluence_cooldown = time.time()

            plan_dir = "LONG" if direction == "BULLISH" else "SHORT"
            atr = estimate_atr(s.mid_price, s.current_iv)
            trade_plan = compute_trade_plan(
                s.symbol, plan_dir, s.mid_price, atr=atr,
            )

            events.append({
                "type": "confluence",
                "direction": direction,
                "aligned": aligned_count,
                "conviction": conviction,
                "signal_score": s.signal_score,
                "trade_plan": trade_plan,
            })
            self._history.append(SessionEvent(
                timestamp=now.isoformat(),
                event_type="confluence",
                phase=phase.value,
                detail=f"{aligned_count}/5 {direction} — score {s.signal_score:.1f}",
            ))
            self._day_signals.append({
                "time": now.strftime("%H:%M"),
                "direction": direction,
                "score": s.signal_score,
                "aligned": aligned_count,
                "price": s.mid_price,
            })

        # ── VPIN risk detection ───────────────────────────────────
        vpin_spike = False
        if s.vpin - self._last_vpin > 0.2 and s.vpin > 0.6:
            vpin_spike = True
            events.append({
                "type": "vpin_spike",
                "from": round(self._last_vpin, 2),
                "to": round(s.vpin, 2),
                "detail": f"VPIN spiked {self._last_vpin:.2f} -> {s.vpin:.2f} — informed flow entering",
            })
            self._history.append(SessionEvent(
                timestamp=now.isoformat(),
                event_type="vpin_spike",
                phase=phase.value,
                detail=f"VPIN {self._last_vpin:.2f} -> {s.vpin:.2f}",
            ))
        self._last_vpin = s.vpin

        # ── Conflict detection ─────────────────────────────────────
        conflicts = _detect_conflicts(scores, s.gex_regime, s.momentum_signal, s.vpin)

        # ── Risk narrative (direction-aware) ──────────────────────
        risk_narrative = _narrate_risk(
            s.vpin, s.dark_pool_alert, s.dark_pool_side, short_interest,
            direction, s.ofi_trend,
        )

        # ── Summary narrative (scenario-aware) ────────────────────
        parts = []

        # Lead with scenario
        parts.append(f"{SCENARIO_LABELS[scenario]} regime")

        if aligned_count >= 3:
            parts.append(f"{aligned_count} of 5 signal categories align {direction.lower()}")
        elif aligned_count >= 2:
            parts.append(f"{aligned_count} of 5 categories lean {direction.lower()}, watching for more")
        else:
            parts.append("Signals mixed — no clear directional consensus")

        parts.append(f"Signal score {s.signal_score:.1f}/10")

        # Add the most important conflict if any
        if conflicts:
            parts.append(conflicts[0])
        elif s.vpin > 0.7:
            parts.append(f"VPIN {s.vpin:.2f} — toxic flow warning")
        elif s.vpin < 0.4:
            parts.append(f"VPIN clean at {s.vpin:.2f}")

        narrative = ". ".join(parts) + "."

        # ── Build state ───────────────────────────────────────────
        return SessionState(
            phase=phase.value,
            phase_label=PHASE_LABELS[phase],
            phase_description=phase_description,
            phase_end_et=phase_end,
            minutes_remaining=minutes_remaining,
            gex_regime=s.gex_regime,
            gex_narrative=gex_narrative,
            flip_strike=s.gex_flip_strike,
            vix=s.vix_current,
            vix_regime=s.vix_regime,
            gap_pct=round(gap_pct, 2),
            regime_narrative=regime_narrative,
            scenario=scenario.value,
            scenario_label=SCENARIO_LABELS[scenario],
            playbook_do=playbook.get('do', ''),
            playbook_dont=playbook.get('dont', ''),
            playbook_watch=playbook.get('watch', ''),
            risk_level=playbook.get('risk_level', 'MODERATE'),
            conflicts=conflicts,
            aligned_count=aligned_count,
            confluence_direction=direction,
            conviction=conviction,
            categories=categories,
            confluence_fired=confluence_fired,
            trade_plan=trade_plan,
            signal_score=s.signal_score,
            signal_direction=s.signal_direction,
            vpin=s.vpin,
            vpin_danger=s.vpin > 0.7,
            vpin_spike=vpin_spike,
            dark_pool_alert=s.dark_pool_alert,
            dark_pool_side=s.dark_pool_side,
            short_interest=short_interest,
            risk_narrative=risk_narrative,
            narrative=narrative,
            events=events,
        )

    def get_history(self) -> list[dict]:
        """Return today's session events."""
        return [
            {"timestamp": e.timestamp, "type": e.event_type,
             "phase": e.phase, "detail": e.detail}
            for e in self._history
        ]

    def get_summary(self) -> dict:
        """Generate end-of-day session summary."""
        return {
            "date": datetime.now(ET).strftime("%Y-%m-%d"),
            "signals_fired": len(self._day_signals),
            "signals": self._day_signals,
            "events_total": len(self._history),
            "phase_transitions": sum(1 for e in self._history if e.event_type == "phase_change"),
            "vpin_spikes": sum(1 for e in self._history if e.event_type == "vpin_spike"),
            "regime_shifts": sum(1 for e in self._history if e.event_type == "regime_shift"),
            "disclaimer": "Research summary for educational purposes only. Not financial advice.",
        }
