"""
Sector Momentum Rotation Strategy — Dual Momentum with MA Filter

Implements the sector rotation strategy from "151 Trading Strategies"
(Kakushadze & Serur, 2018). This is a systematic strategy that:

1. Computes 1-month and 3-month returns for all 11 GICS sector ETFs
2. Applies an absolute momentum filter (positive 3-month return → above cash)
3. Ranks remaining sectors by composite momentum score
4. Applies a trend filter (price > 200-day SMA)
5. Outputs top 3 sectors to be long, bottom 3 to short/avoid

The key insight: sector momentum is one of the most robust anomalies in
finance. Sectors that outperform tend to KEEP outperforming over 3-6 month
horizons (unlike individual stocks which mean-revert faster). This is because
sector rotation is driven by macro regime changes which are slow-moving.

Consumes data from src/feeds/sector_tracker.py — specifically the
get_sector_performance() and get_sector_rotation() methods which already
fetch price histories for all 11 GICS sector ETFs via yfinance.

This model is stateless per call (like SectorTracker) — it fetches fresh
data each time, relying on the 5-minute TTL cache in sector_tracker.py
to avoid hammering Yahoo Finance.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field, asdict
from typing import Any

import yfinance as yf

log = logging.getLogger("sector-rotation-strategy")

# ── Constants ────────────────────────────────────────────────────────

SECTOR_ETFS: dict[str, str] = {
    "Technology":             "XLK",
    "Financial":              "XLF",
    "Energy":                 "XLE",
    "Healthcare":             "XLV",
    "Industrial":             "XLI",
    "Consumer Staples":       "XLP",
    "Consumer Discretionary": "XLY",
    "Utilities":              "XLU",
    "Real Estate":            "XLRE",
    "Materials":              "XLB",
    "Communication":          "XLC",
}

# Defensive sectors — dominate in RISK_OFF regimes
_DEFENSIVE = {"Utilities", "Consumer Staples", "Healthcare", "Real Estate"}
# Cyclical sectors — dominate in RISK_ON regimes
_CYCLICAL = {"Technology", "Consumer Discretionary", "Communication", "Financial", "Industrial"}

# Momentum weights: 60% recent (1m), 40% intermediate (3m)
# Heavier on 1-month because sector trends are faster-moving than the paper's
# original 12-month absolute + 3-month relative. We use shorter windows because
# the ETF data from yfinance only goes back ~6 months reliably.
_W_1M = 0.6
_W_3M = 0.4

# Cache (separate from sector_tracker's cache — this is strategy output)
_CACHE_TTL = 300  # 5 minutes
_cache: dict[str, tuple[float, Any]] = {}


def _cache_get(key: str) -> Any | None:
    entry = _cache.get(key)
    if entry and (time.time() - entry[0]) < _CACHE_TTL:
        return entry[1]
    return None


def _cache_set(key: str, value: Any) -> None:
    _cache[key] = (time.time(), value)


# ── Dataclass ────────────────────────────────────────────────────────

@dataclass
class SectorRotationSignal:
    """Output of the sector rotation strategy."""

    top_sectors: list[tuple[str, float]]       # [(sector_name, score), ...] — top 3 to go long
    bottom_sectors: list[tuple[str, float]]     # [(sector_name, score), ...] — bottom 3 to avoid/short
    rotation_detected: bool                     # ranking change from last period
    defensive_tilt: bool                        # utilities/staples/healthcare dominating top ranks
    cyclical_tilt: bool                         # tech/discretionary/industrial dominating top ranks
    regime: str                                 # "RISK_ON" / "RISK_OFF" / "TRANSITIONING"
    signal_details: dict                        # per-sector breakdown for frontend

    def to_dict(self) -> dict:
        return asdict(self)


# ── Helpers ──────────────────────────────────────────────────────────

def _pct_change(prices: list[float], days: int) -> float | None:
    """Percentage return over the last N trading days."""
    if len(prices) < days + 1:
        return None
    old = prices[-(days + 1)]
    if old == 0:
        return None
    return round((prices[-1] - old) / old * 100, 2)


def _sma(prices: list[float], period: int) -> float | None:
    """Simple moving average of the last `period` prices."""
    if len(prices) < period:
        return None
    return sum(prices[-period:]) / period


def _fetch_etf_history(symbol: str, period: str = "1y") -> list[float]:
    """Blocking yfinance call — returns daily closes."""
    try:
        tk = yf.Ticker(symbol)
        hist = tk.history(period=period)
        if hist.empty:
            return []
        return hist["Close"].dropna().tolist()
    except Exception as e:
        log.warning("Failed to fetch %s: %s", symbol, e)
        return []


# ── Previous rankings (for rotation detection) ──────────────────────
# We store the last computed ranking so we can detect changes.
# This is module-level state that persists across calls within the same process.
_last_top_3: list[str] = []
_last_bottom_3: list[str] = []


# ── Strategy ─────────────────────────────────────────────────────────

class SectorRotationStrategy:
    """
    Dual momentum sector rotation with MA trend filter.

    Algorithm:
    1. Fetch 1-year daily closes for all 11 sector ETFs
    2. Compute 1-month (~21 trading days) and 3-month (~63 trading days) ROC
    3. Absolute momentum filter: discard sectors with negative 3-month return
       (below cash benchmark — if a sector can't beat 0% over 3 months, skip it)
    4. Composite score = 0.6 * ROC_1m + 0.4 * ROC_3m
    5. MA filter: only include sectors where current price > 200-day SMA
    6. Rank by composite score → top 3 long, bottom 3 short/avoid
    7. Detect regime (RISK_ON/RISK_OFF) based on which sectors dominate
    """

    async def compute(self) -> SectorRotationSignal:
        """Run the full strategy and return a signal."""
        cached = _cache_get("sector_rotation_signal")
        if cached is not None:
            return cached

        # Step 1: Fetch 1-year daily closes for all sector ETFs in parallel
        symbols = list(SECTOR_ETFS.values())
        sector_names = list(SECTOR_ETFS.keys())

        tasks = [
            asyncio.to_thread(_fetch_etf_history, sym, "1y")
            for sym in symbols
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        histories: dict[str, list[float]] = {}
        for sym, res in zip(symbols, results):
            if isinstance(res, Exception):
                log.warning("Fetch error for %s: %s", sym, res)
                histories[sym] = []
            else:
                histories[sym] = res

        # Step 2-5: Score each sector
        signal_details: dict[str, dict] = {}
        scored: list[tuple[str, float]] = []      # sectors passing all filters
        all_scored: list[tuple[str, float]] = []   # all sectors with scores (for bottom ranking)

        for sector, etf in SECTOR_ETFS.items():
            prices = histories.get(etf, [])
            detail: dict[str, Any] = {"etf": etf, "prices_available": len(prices)}

            # Compute returns
            roc_1m = _pct_change(prices, 21)
            roc_3m = _pct_change(prices, 63)
            sma_200 = _sma(prices, 200)
            current_price = prices[-1] if prices else None

            detail["roc_1m"] = roc_1m
            detail["roc_3m"] = roc_3m
            detail["sma_200"] = round(sma_200, 2) if sma_200 else None
            detail["current_price"] = round(current_price, 2) if current_price else None

            # Composite momentum score
            if roc_1m is not None and roc_3m is not None:
                composite = round(_W_1M * roc_1m + _W_3M * roc_3m, 2)
            else:
                composite = None

            detail["composite_score"] = composite

            # Absolute momentum filter: 3-month return must be positive
            passes_abs = roc_3m is not None and roc_3m > 0
            detail["passes_absolute_momentum"] = passes_abs

            # MA filter: price must be above 200-day SMA
            passes_ma = (
                current_price is not None
                and sma_200 is not None
                and current_price > sma_200
            )
            detail["passes_ma_filter"] = passes_ma
            detail["above_200sma"] = passes_ma

            # Track all sectors for bottom ranking
            if composite is not None:
                all_scored.append((sector, composite))

            # Only sectors passing BOTH filters are candidates for the long portfolio
            if passes_abs and passes_ma and composite is not None:
                scored.append((sector, composite))
                detail["eligible"] = True
            else:
                detail["eligible"] = False

            signal_details[sector] = detail

        # Step 6: Rank
        scored.sort(key=lambda x: x[1], reverse=True)
        all_scored.sort(key=lambda x: x[1], reverse=True)

        top_sectors = scored[:3]
        # Bottom sectors = worst 3 from ALL sectors (not just filtered ones)
        bottom_sectors = all_scored[-3:] if len(all_scored) >= 3 else all_scored

        # Step 7: Detect rotation (did the top/bottom 3 change?)
        global _last_top_3, _last_bottom_3
        current_top_names = [s[0] for s in top_sectors]
        current_bottom_names = [s[0] for s in bottom_sectors]

        rotation_detected = (
            bool(_last_top_3)
            and current_top_names != _last_top_3
        )

        _last_top_3 = current_top_names
        _last_bottom_3 = current_bottom_names

        # Step 8: Regime classification
        # Count how many of the top 3 are defensive vs cyclical
        top_defensive = sum(1 for s, _ in top_sectors if s in _DEFENSIVE)
        top_cyclical = sum(1 for s, _ in top_sectors if s in _CYCLICAL)

        defensive_tilt = top_defensive >= 2
        cyclical_tilt = top_cyclical >= 2

        if defensive_tilt:
            regime = "RISK_OFF"
        elif cyclical_tilt:
            regime = "RISK_ON"
        else:
            regime = "TRANSITIONING"

        signal = SectorRotationSignal(
            top_sectors=top_sectors,
            bottom_sectors=bottom_sectors,
            rotation_detected=rotation_detected,
            defensive_tilt=defensive_tilt,
            cyclical_tilt=cyclical_tilt,
            regime=regime,
            signal_details=signal_details,
        )

        _cache_set("sector_rotation_signal", signal)
        return signal
