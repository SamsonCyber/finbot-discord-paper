"""
Volatility Profiler — Understand a stock's personality.

VELO moves nothing like AAPL. A 5% move on AAPL is a crisis.
A 5% move on VELO is Tuesday. This module profiles each ticker's
volatility regime so signals can be calibrated accordingly.

Regimes:
  - BLUE CHIP:       Institutional, stable, low vol (AAPL, MSFT, JNJ)
  - STEADY MOVER:    Normal volatility, predictable (AMD, META)
  - SPICY:           Above-average vol, options-heavy (TSLA, MARA)
  - MOVES LIKE CRACK: Low float, insane swings, reversal machine (VELO, GME pre-split)

Each regime adjusts signal thresholds so we don't cry wolf on volatile
tickers or sleep through real signals on stable ones.
"""

import math
import time
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import httpx
except ImportError:
    httpx = None


CACHE_DIR = Path.home() / ".secrets" / "vol_profiles"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_TTL = 86400  # 24 hours


@dataclass
class VolatilityProfile:
    """A stock's volatility personality."""
    symbol: str
    regime: str                     # BLUE_CHIP, STEADY_MOVER, SPICY, MOVES_LIKE_CRACK
    regime_label: str               # Human-readable with emoji
    personality: str                # One-line description

    # Core metrics
    avg_daily_range_pct: float      # Average (high-low)/close as %
    avg_daily_return_std: float     # Annualized volatility
    avg_true_range_pct: float      # ATR as % of price
    intraday_reversal_score: float  # 0-1, how often it reverses same-day
    mean_reversion_strength: float  # 0-1, tendency to snap back
    float_turnover_ratio: float    # Avg volume / float (if available)
    gap_frequency: float           # % of days with >2% overnight gap
    max_daily_move_pct: float      # Biggest single-day move in sample
    avg_spread_bps: float          # Average spread in basis points

    # Calibrated thresholds
    vpin_threshold_elevated: float  # VPIN above this = "elevated" for this ticker
    vpin_threshold_danger: float    # VPIN above this = "danger"
    volume_spike_threshold: float   # Relative volume above this = unusual
    price_move_noise_pct: float    # Moves below this % are noise
    momentum_lookback: int         # Ticks to look back for momentum signal
    signal_score_bias: float       # Adjustment to composite signal (-1 to +1)

    # Metadata
    sample_days: int = 0
    computed_at: float = 0.0
    data_source: str = "alpaca"

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "regime": self.regime,
            "regime_label": self.regime_label,
            "personality": self.personality,
            "metrics": {
                "avg_daily_range_pct": round(self.avg_daily_range_pct, 2),
                "annualized_vol": round(self.avg_daily_return_std, 2),
                "avg_true_range_pct": round(self.avg_true_range_pct, 2),
                "intraday_reversal_score": round(self.intraday_reversal_score, 2),
                "mean_reversion_strength": round(self.mean_reversion_strength, 2),
                "float_turnover_ratio": round(self.float_turnover_ratio, 2),
                "gap_frequency": round(self.gap_frequency, 2),
                "max_daily_move_pct": round(self.max_daily_move_pct, 2),
                "avg_spread_bps": round(self.avg_spread_bps, 1),
            },
            "thresholds": {
                "vpin_elevated": round(self.vpin_threshold_elevated, 3),
                "vpin_danger": round(self.vpin_threshold_danger, 3),
                "volume_spike": round(self.volume_spike_threshold, 1),
                "price_noise_pct": round(self.price_move_noise_pct, 2),
                "momentum_lookback": self.momentum_lookback,
                "signal_bias": round(self.signal_score_bias, 2),
            },
            "sample_days": self.sample_days,
            "computed_at": self.computed_at,
        }


def _classify_regime(
    avg_range: float,
    ann_vol: float,
    reversal_score: float,
    float_turnover: float,
    gap_freq: float,
    max_move: float,
) -> tuple[str, str, str]:
    """
    Classify a stock into a volatility regime.

    Returns (regime_key, regime_label, personality_description)
    """
    # Composite volatility score (0-100)
    vol_score = 0.0

    # Daily range contribution (0-30)
    if avg_range > 8.0:
        vol_score += 30
    elif avg_range > 4.0:
        vol_score += 20
    elif avg_range > 2.0:
        vol_score += 10
    else:
        vol_score += 5

    # Annualized vol contribution (0-25)
    if ann_vol > 100:
        vol_score += 25
    elif ann_vol > 60:
        vol_score += 18
    elif ann_vol > 35:
        vol_score += 10
    else:
        vol_score += 5

    # Float turnover contribution (0-20)
    if float_turnover > 0.5:
        vol_score += 20
    elif float_turnover > 0.2:
        vol_score += 12
    elif float_turnover > 0.05:
        vol_score += 5
    else:
        vol_score += 2

    # Gap frequency contribution (0-15)
    if gap_freq > 0.3:
        vol_score += 15
    elif gap_freq > 0.15:
        vol_score += 8
    else:
        vol_score += 3

    # Max single-day move contribution (0-10)
    if max_move > 20:
        vol_score += 10
    elif max_move > 10:
        vol_score += 6
    elif max_move > 5:
        vol_score += 3
    else:
        vol_score += 1

    # Classify
    if vol_score >= 65:
        return (
            "MOVES_LIKE_CRACK",
            "MOVES LIKE CRACK",
            f"Low float chaos machine. Avg daily range {avg_range:.1f}%, "
            f"swings up to {max_move:.0f}% in a single day. "
            f"{'Reverses same-day often — ' if reversal_score > 0.5 else ''}"
            f"Not for the faint of heart."
        )
    elif vol_score >= 45:
        return (
            "SPICY",
            "SPICY",
            f"Above-average volatility. Daily range {avg_range:.1f}%, "
            f"annualized vol {ann_vol:.0f}%. "
            f"{'Gaps frequently. ' if gap_freq > 0.15 else ''}"
            f"Options activity likely drives price."
        )
    elif vol_score >= 25:
        return (
            "STEADY_MOVER",
            "STEADY MOVER",
            f"Normal volatility. Daily range {avg_range:.1f}%, "
            f"annualized vol {ann_vol:.0f}%. "
            f"Predictable enough for standard signal thresholds."
        )
    else:
        return (
            "BLUE_CHIP",
            "BLUE CHIP",
            f"Institutional, low volatility. Daily range {avg_range:.1f}%, "
            f"annualized vol {ann_vol:.0f}%. "
            f"Moves slowly but signals here are HIGH conviction."
        )


def _compute_thresholds(regime: str, avg_range: float, ann_vol: float) -> dict:
    """
    Compute calibrated signal thresholds based on volatility regime.

    The idea: a VPIN spike that's alarming for AAPL is background noise for VELO.
    Scale thresholds proportionally to the stock's typical behavior.
    """
    if regime == "MOVES_LIKE_CRACK":
        return {
            "vpin_elevated": 0.70,       # Higher bar — VPIN is always elevated
            "vpin_danger": 0.85,
            "volume_spike": 3.0,         # Needs 3x to be unusual
            "price_noise_pct": avg_range * 0.6,  # 60% of avg range is noise
            "momentum_lookback": 30,     # Shorter — moves fast
            "signal_bias": -0.5,         # Penalize — signals less reliable
        }
    elif regime == "SPICY":
        return {
            "vpin_elevated": 0.55,
            "vpin_danger": 0.75,
            "volume_spike": 2.0,
            "price_noise_pct": avg_range * 0.4,
            "momentum_lookback": 50,
            "signal_bias": -0.2,
        }
    elif regime == "STEADY_MOVER":
        return {
            "vpin_elevated": 0.45,
            "vpin_danger": 0.65,
            "volume_spike": 1.5,
            "price_noise_pct": avg_range * 0.3,
            "momentum_lookback": 80,
            "signal_bias": 0.0,
        }
    else:  # BLUE_CHIP
        return {
            "vpin_elevated": 0.35,
            "vpin_danger": 0.55,
            "volume_spike": 1.3,
            "price_noise_pct": avg_range * 0.2,
            "momentum_lookback": 120,
            "signal_bias": 0.3,          # Boost — signals are high conviction
        }


async def compute_profile(
    symbol: str,
    api_key: str = "",
    api_secret: str = "",
    days: int = 60,
    force: bool = False,
) -> VolatilityProfile:
    """
    Compute a volatility profile for a ticker.

    Uses Alpaca historical bars to analyze the stock's behavior over
    the last N trading days, then classifies it into a regime.
    """
    symbol = symbol.upper()

    # Check cache
    if not force:
        cached = _load_cache(symbol)
        if cached:
            return cached

    api_key = api_key or os.environ.get("ALPACA_API_KEY", "")
    api_secret = api_secret or os.environ.get("ALPACA_API_SECRET", "")

    if not api_key or not api_secret or not httpx:
        return _synthetic_profile(symbol)

    # Fetch historical bars from Alpaca
    try:
        bars = await _fetch_bars(symbol, api_key, api_secret, days)
    except Exception as e:
        print(f"[VolProfile] Failed to fetch bars for {symbol}: {e}")
        return _synthetic_profile(symbol)

    if len(bars) < 10:
        return _synthetic_profile(symbol)

    # Compute metrics
    closes = np.array([b["c"] for b in bars])
    highs = np.array([b["h"] for b in bars])
    lows = np.array([b["l"] for b in bars])
    opens = np.array([b["o"] for b in bars])
    volumes = np.array([b["v"] for b in bars])

    # Daily range as % of close
    daily_ranges = (highs - lows) / closes * 100
    avg_range = float(np.mean(daily_ranges))

    # Daily returns
    returns = np.diff(closes) / closes[:-1]
    ann_vol = float(np.std(returns) * math.sqrt(252) * 100)

    # ATR (Average True Range)
    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(
            np.abs(highs[1:] - closes[:-1]),
            np.abs(lows[1:] - closes[:-1])
        )
    )
    atr = float(np.mean(tr))
    atr_pct = atr / float(np.mean(closes)) * 100

    # Intraday reversal score: how often does the stock close in opposite
    # direction of its intraday high/low?
    # If open-to-high > open-to-low but close < open, that's a reversal
    reversals = 0
    for i in range(len(bars)):
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        up_move = h - o
        down_move = o - l
        if up_move > down_move and c < o:
            reversals += 1  # Rallied then reversed down
        elif down_move > up_move and c > o:
            reversals += 1  # Dropped then reversed up
    reversal_score = reversals / max(len(bars), 1)

    # Mean reversion strength: correlation of today's return with next day's
    if len(returns) > 5:
        corr = float(np.corrcoef(returns[:-1], returns[1:])[0, 1])
        mr_strength = max(0.0, min(1.0, -corr))  # Negative corr = mean reverting
    else:
        mr_strength = 0.5

    # Float turnover (if we had float data — approximate with volume/market_cap proxy)
    avg_volume = float(np.mean(volumes))
    # Use price * volume as a proxy; real float needs separate API
    float_turnover = avg_volume / max(avg_volume * 20, 1)  # Rough approximation

    # Gap frequency: % of days with >2% overnight gap
    gaps = 0
    for i in range(1, len(bars)):
        gap_pct = abs(opens[i] - closes[i - 1]) / closes[i - 1] * 100
        if gap_pct > 2.0:
            gaps += 1
    gap_freq = gaps / max(len(bars) - 1, 1)

    # Max single-day move
    max_move = float(np.max(np.abs(returns) * 100))

    # Average spread (we don't have this from daily bars — estimate from price)
    # Lower-priced stocks tend to have wider spreads
    avg_price = float(np.mean(closes))
    if avg_price < 5:
        avg_spread_bps = 50  # ~0.5%
    elif avg_price < 20:
        avg_spread_bps = 15
    elif avg_price < 100:
        avg_spread_bps = 5
    else:
        avg_spread_bps = 2

    # Classify
    regime, regime_label, personality = _classify_regime(
        avg_range, ann_vol, reversal_score, float_turnover, gap_freq, max_move
    )

    # Compute calibrated thresholds
    thresholds = _compute_thresholds(regime, avg_range, ann_vol)

    profile = VolatilityProfile(
        symbol=symbol,
        regime=regime,
        regime_label=regime_label,
        personality=personality,
        avg_daily_range_pct=avg_range,
        avg_daily_return_std=ann_vol,
        avg_true_range_pct=atr_pct,
        intraday_reversal_score=reversal_score,
        mean_reversion_strength=mr_strength,
        float_turnover_ratio=float_turnover,
        gap_frequency=gap_freq,
        max_daily_move_pct=max_move,
        avg_spread_bps=avg_spread_bps,
        vpin_threshold_elevated=thresholds["vpin_elevated"],
        vpin_threshold_danger=thresholds["vpin_danger"],
        volume_spike_threshold=thresholds["volume_spike"],
        price_move_noise_pct=thresholds["price_noise_pct"],
        momentum_lookback=thresholds["momentum_lookback"],
        signal_score_bias=thresholds["signal_bias"],
        sample_days=len(bars),
        computed_at=time.time(),
        data_source="alpaca",
    )

    # Cache
    _save_cache(profile)

    return profile


async def _fetch_bars(
    symbol: str,
    api_key: str,
    api_secret: str,
    days: int = 60,
) -> list[dict]:
    """Fetch daily bars from Alpaca Data API."""
    from datetime import datetime, timedelta

    end = datetime.utcnow()
    start = end - timedelta(days=days + 10)  # Extra buffer for weekends

    url = f"https://data.alpaca.markets/v2/stocks/{symbol}/bars"
    params = {
        "timeframe": "1Day",
        "start": start.strftime("%Y-%m-%dT00:00:00Z"),
        "end": end.strftime("%Y-%m-%dT00:00:00Z"),
        "limit": str(days),
        "feed": "sip",
    }

    headers = {
        "APCA-API-KEY-ID": api_key,
        "APCA-API-SECRET-KEY": api_secret,
    }

    async with httpx.AsyncClient() as client:
        resp = await client.get(url, params=params, headers=headers, timeout=15)
        resp.raise_for_status()
        data = resp.json()

    bars = data.get("bars", [])
    if not bars:
        return []

    return [
        {
            "o": bar["o"],
            "h": bar["h"],
            "l": bar["l"],
            "c": bar["c"],
            "v": bar["v"],
            "t": bar["t"],
        }
        for bar in bars
    ]


def _synthetic_profile(symbol: str) -> VolatilityProfile:
    """Generate a synthetic profile when historical data isn't available."""
    # Use symbol hash for deterministic but varied values
    h = sum(ord(c) for c in symbol)

    avg_range = 1.5 + (h % 10) * 0.8  # 1.5% to 9.5%
    ann_vol = 15 + (h % 20) * 5       # 15% to 115%
    reversal = 0.2 + (h % 6) * 0.1
    float_turn = 0.02 + (h % 8) * 0.06
    gap_freq = 0.05 + (h % 5) * 0.06
    max_move = 3 + (h % 15) * 1.5

    regime, regime_label, personality = _classify_regime(
        avg_range, ann_vol, reversal, float_turn, gap_freq, max_move
    )
    thresholds = _compute_thresholds(regime, avg_range, ann_vol)

    return VolatilityProfile(
        symbol=symbol,
        regime=regime,
        regime_label=regime_label,
        personality=personality,
        avg_daily_range_pct=avg_range,
        avg_daily_return_std=ann_vol,
        avg_true_range_pct=avg_range * 0.8,
        intraday_reversal_score=reversal,
        mean_reversion_strength=0.5,
        float_turnover_ratio=float_turn,
        gap_frequency=gap_freq,
        max_daily_move_pct=max_move,
        avg_spread_bps=10,
        vpin_threshold_elevated=thresholds["vpin_elevated"],
        vpin_threshold_danger=thresholds["vpin_danger"],
        volume_spike_threshold=thresholds["volume_spike"],
        price_move_noise_pct=thresholds["price_noise_pct"],
        momentum_lookback=thresholds["momentum_lookback"],
        signal_score_bias=thresholds["signal_bias"],
        sample_days=0,
        computed_at=time.time(),
        data_source="synthetic",
    )


def _load_cache(symbol: str) -> Optional[VolatilityProfile]:
    """Load cached profile if it exists and isn't stale."""
    from src.input_guard import safe_ticker
    cache_file = CACHE_DIR / f"{safe_ticker(symbol)}.json"
    if not cache_file.exists():
        return None

    try:
        data = json.loads(cache_file.read_text())
        if time.time() - data.get("computed_at", 0) > CACHE_TTL:
            return None

        metrics = data.get("metrics", {})
        thresholds = data.get("thresholds", {})

        return VolatilityProfile(
            symbol=data["symbol"],
            regime=data["regime"],
            regime_label=data["regime_label"],
            personality=data["personality"],
            avg_daily_range_pct=metrics.get("avg_daily_range_pct", 3),
            avg_daily_return_std=metrics.get("annualized_vol", 30),
            avg_true_range_pct=metrics.get("avg_true_range_pct", 2),
            intraday_reversal_score=metrics.get("intraday_reversal_score", 0.3),
            mean_reversion_strength=metrics.get("mean_reversion_strength", 0.5),
            float_turnover_ratio=metrics.get("float_turnover_ratio", 0.05),
            gap_frequency=metrics.get("gap_frequency", 0.1),
            max_daily_move_pct=metrics.get("max_daily_move_pct", 5),
            avg_spread_bps=metrics.get("avg_spread_bps", 5),
            vpin_threshold_elevated=thresholds.get("vpin_elevated", 0.45),
            vpin_threshold_danger=thresholds.get("vpin_danger", 0.65),
            volume_spike_threshold=thresholds.get("volume_spike", 1.5),
            price_move_noise_pct=thresholds.get("price_noise_pct", 1.0),
            momentum_lookback=thresholds.get("momentum_lookback", 80),
            signal_score_bias=thresholds.get("signal_bias", 0),
            sample_days=data.get("sample_days", 0),
            computed_at=data.get("computed_at", 0),
            data_source=data.get("data_source", "cached"),
        )
    except Exception:
        return None


def _save_cache(profile: VolatilityProfile):
    """Save profile to cache."""
    from src.input_guard import safe_ticker
    cache_file = CACHE_DIR / f"{safe_ticker(profile.symbol)}.json"
    try:
        cache_file.write_text(json.dumps(profile.to_dict(), indent=2))
    except Exception:
        pass
