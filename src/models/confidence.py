"""
AI Confidence Score — "Should I Buy Right Now?"

Computes a 0-100% confidence score by combining multiple quantitative
signals using a weighted Bayesian-inspired approach. Each signal
contributes based on its reliability and current strength.

Score Ranges:
     0-20:  STRONG SELL
    20-35:  SELL
    35-50:  LEAN SHORT / NEUTRAL
    50-65:  LEAN LONG / NEUTRAL
    65-80:  BUY
    80-100: STRONG BUY

Signal Groups:
    Flow Signals        (40%) — VPIN, Order Flow Imbalance, Dark Pool
    Positioning Signals (30%) — GEX Regime, IV Regime, Put/Call Ratio
    Technical Signals   (20%) — VWAP Position, Momentum, Mean Reversion
    Volume Signals      (10%) — Relative Volume, Kyle's Lambda
"""

from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Signal definitions: (name, metric_key, weight, scoring_func)
# Each scoring function takes a metric value and returns a contribution
# in the range [-weight, +weight].
# ---------------------------------------------------------------------------

def _score_vpin(value: Optional[float], weight: int = 15) -> dict:
    """Score VPIN (Volume-synchronized Probability of Informed Trading).

    VPIN measures toxicity of order flow. Low VPIN means retail/passive flow
    dominates — safe to provide liquidity. High VPIN means informed traders
    are active — dangerous.

    Thresholds:
        <0.3  very bullish (+15) — safe, low toxicity
        0.3-0.5 neutral (0)
        0.5-0.6 slightly bearish (-5)
        0.6-0.8 bearish (-10)
        >0.8  very bearish (-15) — toxic flow
    """
    if value is None:
        return {'signal': 'NO_DATA', 'contribution': 0}

    if value < 0.3:
        signal = 'SAFE'
        contribution = weight
    elif value < 0.5:
        signal = 'NORMAL'
        contribution = 0
    elif value < 0.6:
        signal = 'ELEVATED'
        contribution = -weight * 0.33
    elif value < 0.8:
        signal = 'HIGH'
        contribution = -weight * 0.67
    else:
        signal = 'TOXIC'
        contribution = -weight

    return {'signal': signal, 'contribution': round(contribution, 1)}


def _score_order_flow(value: Optional[float], weight: int = 15) -> dict:
    """Score order flow imbalance.

    Positive value = buy pressure (accumulation), negative = sell pressure.
    Value is expected as a normalized imbalance ratio in [-10, +10] or similar.

    Thresholds:
        > +3   strong buy pressure (+15)
        +1 to +3  moderate buy (+8)
        -1 to +1  neutral (0)
        -3 to -1  moderate sell (-8)
        < -3   strong sell pressure (-15)
    """
    if value is None:
        return {'signal': 'NO_DATA', 'contribution': 0}

    if value > 3:
        signal = 'ACCUMULATING'
        contribution = weight
    elif value > 1:
        signal = 'BUY_PRESSURE'
        contribution = weight * 0.53
    elif value > -1:
        signal = 'BALANCED'
        contribution = 0
    elif value > -3:
        signal = 'SELL_PRESSURE'
        contribution = -weight * 0.53
    else:
        signal = 'DISTRIBUTING'
        contribution = -weight

    return {'signal': signal, 'contribution': round(contribution, 1)}


def _score_dark_pool(value: Optional[float], weight: int = 10) -> dict:
    """Score dark pool activity.

    Positive value = bullish dark pool prints (institutional buying).
    Negative value = bearish prints (institutional selling).
    Expected range roughly [-5, +5].

    Thresholds:
        > +2   bullish prints (+10)
        +0.5 to +2  slightly bullish (+5)
        -0.5 to +0.5  neutral (0)
        -2 to -0.5  slightly bearish (-5)
        < -2   bearish prints (-10)
    """
    if value is None:
        return {'signal': 'NO_DATA', 'contribution': 0}

    if value > 2:
        signal = 'BULLISH'
        contribution = weight
    elif value > 0.5:
        signal = 'SLIGHTLY_BULLISH'
        contribution = weight * 0.5
    elif value > -0.5:
        signal = 'NEUTRAL'
        contribution = 0
    elif value > -2:
        signal = 'SLIGHTLY_BEARISH'
        contribution = -weight * 0.5
    else:
        signal = 'BEARISH'
        contribution = -weight

    return {'signal': signal, 'contribution': round(contribution, 1)}


def _score_gex(value: Optional[float], weight: int = 15) -> dict:
    """Score Gamma Exposure (GEX) regime.

    Positive GEX = market makers are long gamma = they buy dips and sell rips
    = mean-reverting, stable market. Good for longs.

    Negative GEX = market makers are short gamma = they sell dips and buy rips
    = momentum, volatile market. Risky for longs.

    Thresholds:
        > +1B   strong positive gamma (+10)
        0 to +1B  positive gamma (+5)
        -500M to 0  slightly negative (-3)
        < -500M  negative gamma (-5)
    """
    try:
        value = float(value)
    except (TypeError, ValueError):
        return {'signal': 'NO_DATA', 'contribution': 0}

    if value > 1e9:
        signal = 'STRONG_POSITIVE'
        contribution = weight * 0.67
    elif value > 0:
        signal = 'POSITIVE'
        contribution = weight * 0.33
    elif value > -5e8:
        signal = 'SLIGHTLY_NEGATIVE'
        contribution = -weight * 0.2
    else:
        signal = 'NEGATIVE'
        contribution = -weight * 0.33

    return {'signal': signal, 'contribution': round(contribution, 1)}


def _score_iv_regime(value: Optional[float], weight: int = 10) -> dict:
    """Score implied volatility regime.

    Low IV = options are cheap, good time to buy protection or go long.
    High IV = options are expensive, premium selling territory.

    Value is IV percentile (0-100) or raw IV.

    Thresholds (assuming percentile 0-100):
        < 25   low IV, cheap options (+8)
        25-50  below average (+3)
        50-75  above average (-2)
        > 75   high IV, expensive (-5)
    """
    if value is None:
        return {'signal': 'NO_DATA', 'contribution': 0}

    if value < 25:
        signal = 'LOW'
        contribution = weight * 0.8
    elif value < 50:
        signal = 'BELOW_AVG'
        contribution = weight * 0.3
    elif value < 75:
        signal = 'ABOVE_AVG'
        contribution = -weight * 0.2
    else:
        signal = 'HIGH'
        contribution = -weight * 0.5

    return {'signal': signal, 'contribution': round(contribution, 1)}


def _score_put_call_ratio(value: Optional[float], weight: int = 5) -> dict:
    """Score put/call ratio (contrarian indicator).

    Extreme bearish sentiment (high P/C) is contrarian bullish — everyone is
    already hedged, so the market tends to bounce.

    Extreme bullish sentiment (low P/C) is contrarian bearish — complacency.

    Thresholds:
        > 1.2   extreme bearish sentiment = contrarian bullish (+5)
        0.8-1.2  normal range (0)
        0.5-0.8  bullish sentiment = slight contrarian caution (-2)
        < 0.5   extreme bullish sentiment = contrarian bearish (-5)
    """
    if value is None:
        return {'signal': 'NO_DATA', 'contribution': 0}

    if value > 1.2:
        signal = 'CONTRARIAN_BULLISH'
        contribution = weight
    elif value > 0.8:
        signal = 'NORMAL'
        contribution = 0
    elif value > 0.5:
        signal = 'SLIGHT_COMPLACENCY'
        contribution = -weight * 0.4
    else:
        signal = 'CONTRARIAN_BEARISH'
        contribution = -weight

    return {'signal': signal, 'contribution': round(contribution, 1)}


def _score_vwap(value: Optional[float], weight: int = 10) -> dict:
    """Score price position relative to VWAP.

    Value is the percentage distance from VWAP.
    Positive = price above VWAP (bullish), negative = below (bearish).

    Thresholds:
        > +0.5%  solidly above VWAP (+10)
        0 to +0.5%  slightly above (+5)
        -0.5% to 0  slightly below (-5)
        < -0.5%  solidly below VWAP (-10)
    """
    if value is None:
        return {'signal': 'NO_DATA', 'contribution': 0}

    if value > 0.5:
        signal = 'ABOVE'
        contribution = weight
    elif value > 0:
        signal = 'SLIGHTLY_ABOVE'
        contribution = weight * 0.5
    elif value > -0.5:
        signal = 'SLIGHTLY_BELOW'
        contribution = -weight * 0.5
    else:
        signal = 'BELOW'
        contribution = -weight

    return {'signal': signal, 'contribution': round(contribution, 1)}


def _score_momentum(value: Optional[float], weight: int = 5) -> dict:
    """Score price momentum.

    Positive value = upward momentum, negative = downward.
    Expected as a normalized momentum score.

    Thresholds:
        > +1   strong positive (+5)
        0 to +1  mild positive (+2)
        -1 to 0  mild negative (-2)
        < -1   strong negative (-5)
    """
    if value is None:
        return {'signal': 'NO_DATA', 'contribution': 0}

    try:
        value = float(value)
    except (TypeError, ValueError):
        return {'signal': 'NO_DATA', 'contribution': 0}

    if value > 1:
        signal = 'STRONG_UP'
        contribution = weight
    elif value > 0:
        signal = 'MILD_UP'
        contribution = weight * 0.4
    elif value > -1:
        signal = 'MILD_DOWN'
        contribution = -weight * 0.4
    else:
        signal = 'STRONG_DOWN'
        contribution = -weight

    return {'signal': signal, 'contribution': round(contribution, 1)}


def _score_mean_reversion(value: Optional[float], weight: int = 5) -> dict:
    """Score mean reversion signal.

    Positive value = oversold (buy opportunity), negative = overbought.
    Could be z-score from mean, RSI deviation, etc.

    Thresholds:
        > +2   strongly oversold, buy opportunity (+5)
        +0.5 to +2  mildly oversold (+3)
        -0.5 to +0.5  fair value (0)
        -2 to -0.5  mildly overbought (-2)
        < -2   strongly overbought, caution (-3)
    """
    if value is None:
        return {'signal': 'NO_DATA', 'contribution': 0}

    if value > 2:
        signal = 'OVERSOLD'
        contribution = weight
    elif value > 0.5:
        signal = 'MILDLY_OVERSOLD'
        contribution = weight * 0.6
    elif value > -0.5:
        signal = 'FAIR_VALUE'
        contribution = 0
    elif value > -2:
        signal = 'MILDLY_OVERBOUGHT'
        contribution = -weight * 0.4
    else:
        signal = 'OVERBOUGHT'
        contribution = -weight * 0.6

    return {'signal': signal, 'contribution': round(contribution, 1)}


def _score_relative_volume(value: Optional[float], weight: int = 5) -> dict:
    """Score relative volume (current volume / average volume).

    High relative volume means something is happening — confirms other signals.
    Low relative volume means the market is dead — signals are less reliable.

    Thresholds:
        > 3x   extreme volume, strong confirmation (+5)
        2-3x   high volume, something happening (+3)
        0.8-2x  normal (0)
        0.5-0.8  below average (-1)
        < 0.5   dead market, signals unreliable (-3)
    """
    if value is None:
        return {'signal': 'NO_DATA', 'contribution': 0}

    if value > 3:
        signal = 'EXTREME'
        contribution = weight
    elif value > 2:
        signal = 'HIGH'
        contribution = weight * 0.6
    elif value > 0.8:
        signal = 'NORMAL'
        contribution = 0
    elif value > 0.5:
        signal = 'BELOW_AVG'
        contribution = -weight * 0.2
    else:
        signal = 'DEAD'
        contribution = -weight * 0.6

    return {'signal': signal, 'contribution': round(contribution, 1)}


def _score_kyle_lambda(value: Optional[float], weight: int = 5) -> dict:
    """Score Kyle's Lambda (market impact coefficient).

    Low lambda = deep, liquid market — safe to trade large size.
    High lambda = thin market — your order will move the price.

    Thresholds:
        < 0.001  very liquid, safe (+5)
        0.001-0.002  liquid (+3)
        0.002-0.005  normal (0)
        0.005-0.01  thin market (-3)
        > 0.01  illiquid, dangerous (-5)
    """
    if value is None:
        return {'signal': 'NO_DATA', 'contribution': 0}

    if value < 0.001:
        signal = 'VERY_LIQUID'
        contribution = weight
    elif value < 0.002:
        signal = 'LIQUID'
        contribution = weight * 0.6
    elif value < 0.005:
        signal = 'NORMAL'
        contribution = 0
    elif value < 0.01:
        signal = 'THIN'
        contribution = -weight * 0.6
    else:
        signal = 'ILLIQUID'
        contribution = -weight

    return {'signal': signal, 'contribution': round(contribution, 1)}


# ---------------------------------------------------------------------------
# Signal registry — maps metric keys to scoring functions and metadata
# ---------------------------------------------------------------------------

def _score_book_imbalance(value, weight=10):
    """Score book imbalance. >0.6 = buy pressure, <0.4 = sell pressure."""
    if value is None:
        return {'signal': 'NEUTRAL', 'contribution': 0}
    v = float(value)
    if v > 0.7:
        return {'signal': 'STRONG BUY PRESSURE', 'contribution': weight}
    elif v > 0.6:
        return {'signal': 'BUY PRESSURE', 'contribution': weight * 0.5}
    elif v < 0.3:
        return {'signal': 'STRONG SELL PRESSURE', 'contribution': -weight}
    elif v < 0.4:
        return {'signal': 'SELL PRESSURE', 'contribution': -weight * 0.5}
    return {'signal': 'BALANCED', 'contribution': 0}


def _score_hawkes(value, weight=5):
    """Score Hawkes branching ratio. High = market running hot (risk)."""
    if value is None:
        return {'signal': 'UNKNOWN', 'contribution': 0}
    v = float(value)
    if v > 0.85:
        return {'signal': 'HOT - REACTIVE', 'contribution': -weight}
    elif v > 0.7:
        return {'signal': 'ACTIVE', 'contribution': -weight * 0.3}
    elif v < 0.4:
        return {'signal': 'CALM - EXOGENOUS', 'contribution': weight * 0.5}
    return {'signal': 'NORMAL', 'contribution': 0}


def _score_vix_regime(value: float = None, weight: int = 12) -> dict:
    """Score the VIX regime for confidence.

    VIX < 12:  CALM — slight bearish (complacency warning), contribution -3
    VIX 12-18: NORMAL — neutral, contribution 0
    VIX 18-25: ELEVATED — bearish pressure, contribution -5
    VIX 25-30: HIGH — strong bearish, contribution -8
    VIX 30-40: SPIKE — extreme fear, but CONTRARIAN BUY signal, contribution +5
    VIX > 40:  CRISIS — extreme contrarian buy, contribution +8

    The contrarian logic: historically, buying when VIX > 30 produces excellent
    12-month returns. The crowd panic creates the buying opportunity.
    """
    if value is None or value <= 0:
        return {'signal': 'NO_DATA', 'contribution': 0}

    if value > 40:
        signal = 'CRISIS_CONTRARIAN_BUY'
        contribution = weight * 0.67       # +8
    elif value > 30:
        signal = 'SPIKE_CONTRARIAN_BUY'
        contribution = weight * 0.42       # +5
    elif value > 25:
        signal = 'HIGH'
        contribution = -weight * 0.67      # -8
    elif value > 18:
        signal = 'ELEVATED'
        contribution = -weight * 0.42      # -5
    elif value > 12:
        signal = 'NORMAL'
        contribution = 0
    else:
        signal = 'CALM_COMPLACENCY'
        contribution = -weight * 0.25      # -3

    return {'signal': signal, 'contribution': round(contribution, 1)}


def _score_rv_iv_spread(value, weight=5):
    """Score realized vol vs implied vol spread. RV>IV = options cheap."""
    if value is None:
        return {'signal': 'NEUTRAL', 'contribution': 0}
    v = float(value)
    if v > 0.05:
        return {'signal': 'OPTIONS CHEAP', 'contribution': weight * 0.8}
    elif v > 0.02:
        return {'signal': 'SLIGHTLY CHEAP', 'contribution': weight * 0.3}
    elif v < -0.05:
        return {'signal': 'OPTIONS EXPENSIVE', 'contribution': -weight * 0.5}
    elif v < -0.02:
        return {'signal': 'SLIGHTLY EXPENSIVE', 'contribution': -weight * 0.2}
    return {'signal': 'FAIR', 'contribution': 0}


_SIGNAL_DEFS = [
    # Flow Signals (40%)
    {'name': 'VPIN',                'key': 'vpin',             'weight': 12, 'group': 'Flow',           'func': _score_vpin},
    {'name': 'Order Flow',          'key': 'order_flow',       'weight': 10, 'group': 'Flow',           'func': _score_order_flow},
    {'name': 'Book Imbalance',      'key': 'book_imbalance',   'weight': 10, 'group': 'Flow',           'func': _score_book_imbalance},
    {'name': 'Dark Pool',           'key': 'dark_pool',        'weight':  8, 'group': 'Flow',           'func': _score_dark_pool},
    # Positioning Signals (25%)
    {'name': 'GEX Regime',          'key': 'gex',              'weight': 12, 'group': 'Positioning',    'func': _score_gex},
    {'name': 'IV Regime',           'key': 'iv_percentile',    'weight':  8, 'group': 'Positioning',    'func': _score_iv_regime},
    {'name': 'Put/Call Ratio',      'key': 'put_call_ratio',   'weight':  5, 'group': 'Positioning',    'func': _score_put_call_ratio},
    # Technical Signals (15%)
    {'name': 'VWAP Position',       'key': 'vwap_distance',    'weight':  8, 'group': 'Technical',      'func': _score_vwap},
    {'name': 'Momentum',            'key': 'momentum',         'weight':  4, 'group': 'Technical',      'func': _score_momentum},
    {'name': 'Mean Reversion',      'key': 'mean_reversion',   'weight':  3, 'group': 'Technical',      'func': _score_mean_reversion},
    # Microstructure Signals (15%)
    {'name': 'Hawkes Clustering',   'key': 'hawkes_branching', 'weight':  5, 'group': 'Microstructure', 'func': _score_hawkes},
    {'name': 'RV/IV Spread',        'key': 'rv_iv_spread',     'weight':  5, 'group': 'Microstructure', 'func': _score_rv_iv_spread},
    {'name': "Kyle's Lambda",       'key': 'kyle_lambda',      'weight':  5, 'group': 'Microstructure', 'func': _score_kyle_lambda},
    # Volume Signals (5%)
    {'name': 'Relative Volume',     'key': 'relative_volume',  'weight':  5, 'group': 'Volume',         'func': _score_relative_volume},
    # Macro Signals
    {'name': 'VIX Regime',          'key': 'vix_current',      'weight': 12, 'group': 'Macro',           'func': _score_vix_regime},
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_risk_level(metrics: dict) -> str:
    """Determine how dangerous it is to trade right now.

    Combines VPIN (flow toxicity), Kyle's Lambda (market impact), and
    IV (option cost) into a single risk assessment.

    Returns:
        'LOW'      — VPIN < 0.3 and Lambda < 0.002. Calm market.
        'MODERATE' — Normal ranges. Standard caution.
        'HIGH'     — VPIN > 0.6 or Lambda > 0.005. Elevated risk.
        'EXTREME'  — VPIN > 0.8 and Lambda > 0.01. Stay out.
    """
    vpin = metrics.get('vpin')
    kyle_lambda = metrics.get('kyle_lambda')
    iv = metrics.get('iv_percentile')

    # Default to moderate if we lack data
    if vpin is None and kyle_lambda is None:
        return 'MODERATE'

    vpin = vpin if vpin is not None else 0.4
    kyle_lambda = kyle_lambda if kyle_lambda is not None else 0.003

    # EXTREME: EITHER maxed-out toxicity OR extreme illiquidity is dangerous
    # Requiring BOTH is too conservative — one alone can cause losses
    if vpin > 0.8 or kyle_lambda > 0.01:
        return 'EXTREME'

    # HIGH: either significant toxicity or thin market
    high_vpin = vpin > 0.6
    high_lambda = kyle_lambda > 0.005
    high_iv = iv is not None and iv > 80

    if high_vpin or high_lambda or (high_vpin and high_iv):
        return 'HIGH'

    # LOW: clean flow and liquid market
    if vpin < 0.3 and kyle_lambda < 0.002:
        return 'LOW'

    return 'MODERATE'


def generate_summary(score: int, direction: str, signals: List[dict]) -> str:
    """Generate a human-readable 1-sentence summary.

    Highlights the top 2-3 signals by absolute contribution to explain
    WHY the score is what it is.

    Args:
        score: 0-100 confidence score.
        direction: 'LONG', 'SHORT', or 'NEUTRAL'.
        signals: list of signal dicts with 'name', 'signal', 'contribution'.

    Returns:
        A summary string like:
        "Strong buy signal: low toxicity (VPIN safe), institutional
         accumulation (order flow +18), positive gamma regime (GEX +10)"
    """
    # Sort by absolute contribution, descending
    ranked = sorted(
        [s for s in signals if s['contribution'] != 0],
        key=lambda s: abs(s['contribution']),
        reverse=True,
    )

    # Determine action label from score
    if score >= 80:
        label = 'Strong buy signal'
    elif score >= 65:
        label = 'Buy signal'
    elif score >= 50:
        label = 'Lean long'
    elif score >= 35:
        label = 'Lean short'
    elif score >= 20:
        label = 'Sell signal'
    else:
        label = 'Strong sell signal'

    if not ranked:
        return f'{label}: no significant signals detected'

    # Take top 3 contributors
    top = ranked[:3]
    descriptions = []
    for s in top:
        sign = '+' if s['contribution'] > 0 else ''
        descriptions.append(
            f"{s['name'].lower()} {s['signal'].lower().replace('_', ' ')} "
            f"({sign}{s['contribution']:.0f})"
        )

    return f"{label}: {', '.join(descriptions)}"


def compute_confidence(metrics: dict) -> dict:
    """Compute a 0-100 AI confidence score from current market metrics.

    This is the main entry point. It evaluates every registered signal,
    sums weighted contributions starting from a neutral baseline of 50,
    and returns a detailed breakdown.

    Args:
        metrics: dict mapping metric keys to their current values.
            Expected keys (all optional — missing keys score as 0):
                vpin            — float, 0 to 1
                order_flow      — float, normalized imbalance
                dark_pool       — float, signed activity score
                gex             — float, gamma exposure in dollars
                iv_percentile   — float, 0 to 100
                put_call_ratio  — float, typically 0.3 to 2.0
                vwap_distance   — float, % distance from VWAP
                momentum        — float, normalized momentum score
                mean_reversion  — float, z-score or similar
                relative_volume — float, current_vol / avg_vol ratio
                kyle_lambda     — float, market impact coefficient

    Returns:
        dict with keys:
            score       — int, 0-100 overall confidence
            direction   — str, 'LONG', 'SHORT', or 'NEUTRAL'
            conviction  — str, 'LOW', 'MEDIUM', or 'HIGH'
            signals     — list of per-signal contribution dicts
            summary     — str, human-readable explanation
            risk_level  — str, 'LOW', 'MODERATE', 'HIGH', or 'EXTREME'
    """
    signals = []
    total_contribution = 0.0

    for defn in _SIGNAL_DEFS:
        raw_value = metrics.get(defn['key'])
        result = defn['func'](raw_value, defn['weight'])

        signals.append({
            'name': defn['name'],
            'group': defn['group'],
            'value': raw_value,
            'signal': result['signal'],
            'weight': defn['weight'],
            'contribution': result['contribution'],
        })

        total_contribution += result['contribution']

    # Start at 50 (neutral), add contributions, clamp to [0, 100]
    raw_score = 50 + total_contribution
    score = int(max(0, min(100, round(raw_score))))

    # Determine direction
    if score >= 55:
        direction = 'LONG'
    elif score <= 45:
        direction = 'SHORT'
    else:
        direction = 'NEUTRAL'

    # Determine conviction based on distance from neutral
    distance = abs(score - 50)
    if distance >= 25:
        conviction = 'HIGH'
    elif distance >= 10:
        conviction = 'MEDIUM'
    else:
        conviction = 'LOW'

    risk_level = get_risk_level(metrics)
    summary = generate_summary(score, direction, signals)

    return {
        'score': score,
        'direction': direction,
        'conviction': conviction,
        'signals': signals,
        'summary': summary,
        'risk_level': risk_level,
    }
