"""
Confluence Alert Engine — fires when 3+ independent signal categories align.

Categories (each scored as -1 bearish, 0 neutral, +1 bullish):
  1. Flow: VPIN + order flow + book imbalance
  2. Options: GEX regime + IV percentile + put/call ratio
  3. Technical: momentum + mean reversion + VWAP position
  4. Social: volume anomaly level + sentiment shift
  5. Fundamental: congressional buys/sells + short interest

Fires at most once per ticker per hour (cooldown).
"""

import time
from datetime import datetime, timedelta
from typing import Dict, Optional

# Module-level cooldown tracker: ticker -> last alert unix timestamp
_cooldowns: Dict[str, float] = {}

COOLDOWN_SECONDS = 3600  # 1 hour


# ---------------------------------------------------------------------------
# Category scorers — each returns -1 (bearish), 0 (neutral), or +1 (bullish)
# ---------------------------------------------------------------------------

def _score_flow(metrics: dict) -> int:
    """Score flow category from VPIN, order flow imbalance, and book imbalance.

    Bullish (+1): VPIN < 0.4 AND (ofi buy ratio > 0.6 OR book imbalance > 0.6)
    Bearish (-1): VPIN > 0.6 AND (ofi buy ratio < 0.4 OR book imbalance < 0.4)
    """
    vpin = metrics.get('vpin')
    if vpin is None:
        return 0

    # Normalize — handle both raw float and object with .vpin attribute
    if hasattr(vpin, 'vpin'):
        vpin = vpin.vpin
    if not isinstance(vpin, (int, float)):
        return 0

    # Order flow: try buy_ratio first, fall back to normalized imbalance
    ofi = metrics.get('order_flow')
    ofi_buy_ratio = None
    if ofi is not None:
        if hasattr(ofi, 'buy_ratio'):
            ofi_buy_ratio = ofi.buy_ratio
        elif isinstance(ofi, dict):
            ofi_buy_ratio = ofi.get('buy_ratio')
        elif isinstance(ofi, (int, float)):
            # Normalized imbalance: positive = buy pressure
            # Map to 0-1 ratio roughly: >3 ~ 0.75, <-3 ~ 0.25
            ofi_buy_ratio = 0.5 + min(max(ofi, -5), 5) / 10.0

    # Book imbalance: 0-1 scale, >0.5 = buy side heavier
    bi = metrics.get('book_imbalance')
    bi_val = None
    if bi is not None:
        if hasattr(bi, 'smoothed'):
            bi_val = bi.smoothed
        elif hasattr(bi, 'ratio'):
            bi_val = bi.ratio
        elif isinstance(bi, (int, float)):
            bi_val = float(bi)

    # Bullish check
    if vpin < 0.4:
        if (ofi_buy_ratio is not None and ofi_buy_ratio > 0.6) or \
           (bi_val is not None and bi_val > 0.6):
            return 1

    # Bearish check
    if vpin > 0.6:
        if (ofi_buy_ratio is not None and ofi_buy_ratio < 0.4) or \
           (bi_val is not None and bi_val < 0.4):
            return -1

    return 0


def _score_options(metrics: dict) -> int:
    """Score options category from GEX regime, IV percentile, and put/call ratio.

    Uses 'at least 2 of 3' pattern for non-zero score.
    Bullish conditions: GEX POSITIVE, IV percentile < 30, put/call < 0.8
    Bearish conditions: GEX NEGATIVE, IV percentile > 70, put/call > 1.2
    """
    # GEX regime
    gex = metrics.get('gex')
    gex_regime = None
    if gex is not None:
        if hasattr(gex, 'regime'):
            gex_regime = gex.regime
        elif isinstance(gex, dict):
            gex_regime = gex.get('regime')
        elif isinstance(gex, (int, float)):
            gex_regime = 'POSITIVE' if gex > 0 else 'NEGATIVE'

    # IV percentile
    iv = metrics.get('iv_percentile')
    if iv is not None and hasattr(iv, 'percentile'):
        iv = iv.percentile
    if iv is not None and not isinstance(iv, (int, float)):
        iv = None

    # Put/call ratio
    pc = metrics.get('put_call_ratio')
    pc_val = None
    if pc is not None:
        if hasattr(pc, 'ratio'):
            pc_val = pc.ratio
        elif isinstance(pc, (int, float)):
            pc_val = float(pc)
        elif isinstance(pc, dict):
            pc_val = pc.get('ratio')

    # Count bullish conditions met
    bull_count = 0
    if gex_regime == 'POSITIVE':
        bull_count += 1
    if iv is not None and iv < 30:
        bull_count += 1
    if pc_val is not None and pc_val < 0.8:
        bull_count += 1

    if bull_count >= 2:
        return 1

    # Count bearish conditions met
    bear_count = 0
    if gex_regime == 'NEGATIVE':
        bear_count += 1
    if iv is not None and iv > 70:
        bear_count += 1
    if pc_val is not None and pc_val > 1.2:
        bear_count += 1

    if bear_count >= 2:
        return -1

    return 0


def _score_technical(metrics: dict) -> int:
    """Score technical category from momentum, mean reversion z-score, and VWAP.

    Uses 'at least 2 of 3' pattern for non-zero score.
    Bullish conditions: momentum > 0, z_score > -1.5 (not overbought), price above VWAP
    Bearish conditions: momentum < 0, z_score < 1.5 (not oversold), price below VWAP
    """
    # Momentum
    mom = metrics.get('momentum')
    mom_val = None
    if mom is not None:
        if hasattr(mom, 'value'):
            mom_val = mom.value
        elif hasattr(mom, 'signal'):
            sig = mom.signal
            mom_val = 1.0 if sig in ('STRONG_UP', 'UP') else \
                     -1.0 if sig in ('STRONG_DOWN', 'DOWN') else 0.0
        elif isinstance(mom, (int, float)):
            mom_val = float(mom)

    # Z-score (mean reversion)
    mr = metrics.get('mean_reversion')
    z_score = None
    if mr is not None:
        if hasattr(mr, 'z_score'):
            z_score = mr.z_score
        elif hasattr(mr, 'value'):
            z_score = mr.value
        elif isinstance(mr, (int, float)):
            z_score = float(mr)

    # VWAP position
    vwap = metrics.get('vwap')
    above_vwap = None  # True/False/None
    if vwap is not None:
        if hasattr(vwap, 'price_vs_vwap'):
            above_vwap = vwap.price_vs_vwap == 'ABOVE'
        elif isinstance(vwap, dict):
            above_vwap = vwap.get('price_vs_vwap') == 'ABOVE'
        elif isinstance(vwap, (int, float)):
            # vwap_distance: positive = above
            above_vwap = vwap > 0

    # Also check vwap_distance key directly
    vwap_dist = metrics.get('vwap_distance')
    if above_vwap is None and vwap_dist is not None:
        if isinstance(vwap_dist, (int, float)):
            above_vwap = vwap_dist > 0

    # Count bullish conditions
    bull_count = 0
    if mom_val is not None and mom_val > 0:
        bull_count += 1
    if z_score is not None and z_score > -1.5:
        bull_count += 1
    if above_vwap is True:
        bull_count += 1

    if bull_count >= 2:
        # But only if at least one strong signal (not just neutral z + neutral vwap)
        has_strong = (mom_val is not None and mom_val > 0) or (above_vwap is True)
        if has_strong:
            return 1

    # Count bearish conditions
    bear_count = 0
    if mom_val is not None and mom_val < 0:
        bear_count += 1
    if z_score is not None and z_score < 1.5:
        bear_count += 1
    if above_vwap is False:
        bear_count += 1

    if bear_count >= 2:
        has_strong = (mom_val is not None and mom_val < 0) or (above_vwap is False)
        if has_strong:
            return -1

    return 0


def _score_social(social: Optional[dict] = None) -> int:
    """Score social category from volume anomaly and sentiment shift.

    Bullish: volume anomaly HIGH+ AND sentiment bullish/shifting bullish
    Bearish: volume anomaly HIGH+ AND sentiment bearish/shifting bearish
    """
    if social is None:
        return 0

    # Volume anomaly level: NORMAL, ELEVATED, HIGH, EXTREME
    volume_level = social.get('volume_level', 'NORMAL')
    if isinstance(volume_level, str):
        volume_level = volume_level.upper()
    high_volume = volume_level in ('HIGH', 'EXTREME', 'VERY_HIGH')

    if not high_volume:
        return 0

    # Sentiment: look for direction indicator
    sentiment = social.get('sentiment', '')
    sentiment_shift = social.get('sentiment_shift', '')

    if isinstance(sentiment, str):
        sentiment = sentiment.upper()
    if isinstance(sentiment_shift, str):
        sentiment_shift = sentiment_shift.upper()

    bullish_terms = ('BULLISH', 'POSITIVE', 'BUY', 'LONG')
    bearish_terms = ('BEARISH', 'NEGATIVE', 'SELL', 'SHORT')

    is_bullish = any(t in sentiment for t in bullish_terms) or \
                 any(t in sentiment_shift for t in bullish_terms)
    is_bearish = any(t in sentiment for t in bearish_terms) or \
                 any(t in sentiment_shift for t in bearish_terms)

    if is_bullish and not is_bearish:
        return 1
    if is_bearish and not is_bullish:
        return -1

    return 0


def _score_fundamental(
    congress: Optional[list] = None,
    short_interest: Optional[dict] = None,
) -> int:
    """Score fundamental category from congressional trades and short interest.

    Bullish: net congressional buys > 0 in last 30 days OR short interest declining
    Bearish: net congressional sells > 0 OR short interest rising significantly
    """
    bull_signals = 0
    bear_signals = 0

    # Congressional trades
    if congress:
        net_buys = 0
        cutoff = datetime.utcnow() - timedelta(days=30)
        for trade in congress:
            # Support both dict and object formats
            trade_date = None
            trade_type = None

            if isinstance(trade, dict):
                trade_type = trade.get('type', trade.get('transaction_type', '')).upper()
                trade_date_str = trade.get('date', trade.get('transaction_date', ''))
            else:
                trade_type = getattr(trade, 'type',
                             getattr(trade, 'transaction_type', '')).upper()
                trade_date_str = getattr(trade, 'date',
                               getattr(trade, 'transaction_date', ''))

            # Parse date if string
            if isinstance(trade_date_str, str) and trade_date_str:
                try:
                    trade_date = datetime.fromisoformat(
                        trade_date_str.replace('Z', '+00:00').replace('+00:00', '')
                    )
                except (ValueError, TypeError):
                    trade_date = None

            # Only count recent trades
            if trade_date and trade_date < cutoff:
                continue

            if 'BUY' in trade_type or 'PURCHASE' in trade_type:
                net_buys += 1
            elif 'SELL' in trade_type or 'SALE' in trade_type:
                net_buys -= 1

        if net_buys > 0:
            bull_signals += 1
        elif net_buys < 0:
            bear_signals += 1

    # Short interest
    if short_interest and isinstance(short_interest, dict):
        trend = short_interest.get('trend', '').upper()
        change_pct = short_interest.get('change_pct', 0)

        if trend == 'DECLINING' or (isinstance(change_pct, (int, float)) and change_pct < -5):
            bull_signals += 1
        elif trend == 'RISING' or (isinstance(change_pct, (int, float)) and change_pct > 10):
            bear_signals += 1

    if bull_signals > 0 and bear_signals == 0:
        return 1
    if bear_signals > 0 and bull_signals == 0:
        return -1

    return 0


# ---------------------------------------------------------------------------
# Main confluence check
# ---------------------------------------------------------------------------

def check_confluence(
    ticker: str,
    metrics: dict,
    social: Optional[dict] = None,
    congress: Optional[list] = None,
    short_interest: Optional[dict] = None,
) -> Optional[dict]:
    """Check if multiple independent signal categories are aligning.

    Scores all 5 categories and fires if 3+ point in the same direction.
    Respects a 1-hour cooldown per ticker.

    Args:
        ticker: Stock symbol (e.g. 'AAPL').
        metrics: Dict of current market metrics (VPIN, GEX, momentum, etc.).
        social: Optional dict with 'volume_level' and 'sentiment'/'sentiment_shift'.
        congress: Optional list of congressional trade dicts/objects.
        short_interest: Optional dict with 'trend' and/or 'change_pct'.

    Returns:
        Result dict if confluence detected, None otherwise.
        Result keys: ticker, direction, aligned_count, categories,
                     conviction, signal_score, timestamp
    """
    # Cooldown check
    now = time.time()
    last = _cooldowns.get(ticker, 0)
    if now - last < COOLDOWN_SECONDS:
        return None

    # Score all categories
    category_scores = {
        'Flow': _score_flow(metrics),
        'Options': _score_options(metrics),
        'Technical': _score_technical(metrics),
        'Social': _score_social(social),
        'Fundamental': _score_fundamental(congress, short_interest),
    }

    # Count aligned in each direction
    bullish = [(name, score) for name, score in category_scores.items() if score == 1]
    bearish = [(name, score) for name, score in category_scores.items() if score == -1]

    bull_count = len(bullish)
    bear_count = len(bearish)

    # Need 3+ in same direction
    if bull_count >= 3:
        direction = 'LONG'
        aligned = bullish
    elif bear_count >= 3:
        direction = 'SHORT'
        aligned = bearish
    else:
        return None

    aligned_count = len(aligned)
    conviction = 'HIGH' if aligned_count >= 4 else 'MEDIUM'

    # Compute a rough signal score (0-10 scale)
    # More alignment = stronger score, direction determines polarity
    base = 5.0
    per_category = 1.25  # each aligned category adds 1.25 to distance from neutral
    if direction == 'LONG':
        signal_score = base + aligned_count * per_category
    else:
        signal_score = base - aligned_count * per_category
    signal_score = max(0.0, min(10.0, round(signal_score, 1)))

    # Record cooldown
    _cooldowns[ticker] = now

    return {
        'ticker': ticker,
        'direction': direction,
        'aligned_count': aligned_count,
        'categories': [{'name': name, 'score': score} for name, score in aligned],
        'conviction': conviction,
        'signal_score': signal_score,
        'timestamp': datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'),
    }
