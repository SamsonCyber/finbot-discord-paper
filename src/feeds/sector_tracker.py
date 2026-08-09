"""
Sector Rotation & Market Heatmap — yfinance

Tracks all 11 GICS sector ETFs to identify rotation patterns and generate
treemap-ready heatmap data for the top S&P 500 constituents.

Three main queries:
1. get_sector_performance() — 1d/1w/1m/3m returns for each sector ETF,
   plus strongest/weakest/rotation signal summary.
2. get_market_heatmap(n)   — top N S&P 500 stocks with sector, change %,
   and market cap for treemap visualization.
3. get_sector_rotation()   — cross-timeframe comparison to detect money
   flowing between defensive and cyclical sectors.

Data source: yfinance (via asyncio.to_thread to avoid blocking the loop).
Results are cached for 5 minutes to stay polite to Yahoo Finance.

Architecture:
    SectorTracker is stateless between calls — no polling loop, just
    on-demand async methods with an in-memory TTL cache.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import yfinance as yf

log = logging.getLogger("sector-tracker")

# ── Sector ETF map (all 11 GICS sectors) ────────────────────────────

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

# Timeframe → yfinance period/interval combos
_TIMEFRAMES = {
    "1d": ("5d",  "1d"),   # need a few days of daily bars to get last close
    "1w": ("1mo", "1d"),
    "1m": ("3mo", "1d"),
    "3m": ("6mo", "1d"),
}

# ── Top S&P 500 constituents (by market cap, manually maintained) ────
# Keeping 60 so we can always serve top-50 even if a few fail to fetch.

_SP500_TOP: list[dict[str, str]] = [
    {"symbol": "AAPL",  "name": "Apple",                   "sector": "Technology"},
    {"symbol": "MSFT",  "name": "Microsoft",               "sector": "Technology"},
    {"symbol": "NVDA",  "name": "NVIDIA",                  "sector": "Technology"},
    {"symbol": "AMZN",  "name": "Amazon",                  "sector": "Consumer Discretionary"},
    {"symbol": "GOOGL", "name": "Alphabet A",              "sector": "Communication"},
    {"symbol": "META",  "name": "Meta Platforms",           "sector": "Communication"},
    {"symbol": "BRK-B", "name": "Berkshire Hathaway B",    "sector": "Financial"},
    {"symbol": "LLY",   "name": "Eli Lilly",               "sector": "Healthcare"},
    {"symbol": "AVGO",  "name": "Broadcom",                "sector": "Technology"},
    {"symbol": "JPM",   "name": "JPMorgan Chase",          "sector": "Financial"},
    {"symbol": "TSLA",  "name": "Tesla",                   "sector": "Consumer Discretionary"},
    {"symbol": "UNH",   "name": "UnitedHealth",            "sector": "Healthcare"},
    {"symbol": "XOM",   "name": "Exxon Mobil",             "sector": "Energy"},
    {"symbol": "V",     "name": "Visa",                    "sector": "Financial"},
    {"symbol": "MA",    "name": "Mastercard",              "sector": "Financial"},
    {"symbol": "PG",    "name": "Procter & Gamble",        "sector": "Consumer Staples"},
    {"symbol": "COST",  "name": "Costco",                  "sector": "Consumer Staples"},
    {"symbol": "JNJ",   "name": "Johnson & Johnson",       "sector": "Healthcare"},
    {"symbol": "HD",    "name": "Home Depot",              "sector": "Consumer Discretionary"},
    {"symbol": "ABBV",  "name": "AbbVie",                  "sector": "Healthcare"},
    {"symbol": "WMT",   "name": "Walmart",                 "sector": "Consumer Staples"},
    {"symbol": "NFLX",  "name": "Netflix",                 "sector": "Communication"},
    {"symbol": "BAC",   "name": "Bank of America",         "sector": "Financial"},
    {"symbol": "CRM",   "name": "Salesforce",              "sector": "Technology"},
    {"symbol": "CVX",   "name": "Chevron",                 "sector": "Energy"},
    {"symbol": "KO",    "name": "Coca-Cola",               "sector": "Consumer Staples"},
    {"symbol": "MRK",   "name": "Merck",                   "sector": "Healthcare"},
    {"symbol": "AMD",   "name": "AMD",                     "sector": "Technology"},
    {"symbol": "PEP",   "name": "PepsiCo",                 "sector": "Consumer Staples"},
    {"symbol": "TMO",   "name": "Thermo Fisher",           "sector": "Healthcare"},
    {"symbol": "LIN",   "name": "Linde",                   "sector": "Materials"},
    {"symbol": "CSCO",  "name": "Cisco",                   "sector": "Technology"},
    {"symbol": "ADBE",  "name": "Adobe",                   "sector": "Technology"},
    {"symbol": "ACN",   "name": "Accenture",               "sector": "Technology"},
    {"symbol": "ABT",   "name": "Abbott Labs",             "sector": "Healthcare"},
    {"symbol": "WFC",   "name": "Wells Fargo",             "sector": "Financial"},
    {"symbol": "MCD",   "name": "McDonald's",              "sector": "Consumer Discretionary"},
    {"symbol": "DIS",   "name": "Walt Disney",             "sector": "Communication"},
    {"symbol": "QCOM",  "name": "Qualcomm",                "sector": "Technology"},
    {"symbol": "TXN",   "name": "Texas Instruments",       "sector": "Technology"},
    {"symbol": "GE",    "name": "GE Aerospace",            "sector": "Industrial"},
    {"symbol": "CAT",   "name": "Caterpillar",             "sector": "Industrial"},
    {"symbol": "INTU",  "name": "Intuit",                  "sector": "Technology"},
    {"symbol": "PM",    "name": "Philip Morris",           "sector": "Consumer Staples"},
    {"symbol": "NOW",   "name": "ServiceNow",              "sector": "Technology"},
    {"symbol": "IBM",   "name": "IBM",                     "sector": "Technology"},
    {"symbol": "GS",    "name": "Goldman Sachs",           "sector": "Financial"},
    {"symbol": "NEE",   "name": "NextEra Energy",          "sector": "Utilities"},
    {"symbol": "PLD",   "name": "Prologis",                "sector": "Real Estate"},
    {"symbol": "RTX",   "name": "RTX Corp",                "sector": "Industrial"},
    {"symbol": "ISRG",  "name": "Intuitive Surgical",      "sector": "Healthcare"},
    {"symbol": "HON",   "name": "Honeywell",               "sector": "Industrial"},
    {"symbol": "AMAT",  "name": "Applied Materials",       "sector": "Technology"},
    {"symbol": "BKNG",  "name": "Booking Holdings",        "sector": "Consumer Discretionary"},
    {"symbol": "SPGI",  "name": "S&P Global",              "sector": "Financial"},
    {"symbol": "UNP",   "name": "Union Pacific",           "sector": "Industrial"},
    {"symbol": "ADP",   "name": "ADP",                     "sector": "Industrial"},
    {"symbol": "SYK",   "name": "Stryker",                 "sector": "Healthcare"},
    {"symbol": "T",     "name": "AT&T",                    "sector": "Communication"},
    {"symbol": "VRTX",  "name": "Vertex Pharma",           "sector": "Healthcare"},
]

# ── TTL cache ────────────────────────────────────────────────────────

_CACHE_TTL = 300  # 5 minutes

_cache: dict[str, tuple[float, Any]] = {}


def _cache_get(key: str) -> Any | None:
    """Return cached value if still fresh, else None."""
    entry = _cache.get(key)
    if entry and (time.time() - entry[0]) < _CACHE_TTL:
        return entry[1]
    return None


def _cache_set(key: str, value: Any) -> None:
    _cache[key] = (time.time(), value)


# ── Helpers ──────────────────────────────────────────────────────────

def _pct_change(prices: list[float], days: int) -> float | None:
    """Percentage change over the last *days* trading days.

    Returns None if not enough data.
    """
    if len(prices) < days + 1:
        return None
    old = prices[-(days + 1)]
    new = prices[-1]
    if old == 0:
        return None
    return round((new - old) / old * 100, 2)


def _fetch_etf_history(symbol: str, period: str) -> list[float]:
    """Blocking yfinance call — run via asyncio.to_thread."""
    try:
        tk = yf.Ticker(symbol)
        hist = tk.history(period=period)
        if hist.empty:
            return []
        return hist["Close"].dropna().tolist()
    except Exception as e:
        log.warning("yfinance fetch failed for %s: %s", symbol, e)
        return []


def _fetch_etf_full(symbol: str, period: str = "6mo") -> dict:
    """Blocking yfinance call — returns close, volume, and dates."""
    try:
        tk = yf.Ticker(symbol)
        hist = tk.history(period=period)
        if hist.empty:
            return {"close": [], "volume": [], "dates": []}
        close = hist["Close"].dropna()
        vol = hist["Volume"].reindex(close.index).fillna(0)
        return {
            "close": close.tolist(),
            "volume": vol.tolist(),
            "dates": [d.strftime("%Y-%m-%d") for d in close.index],
        }
    except Exception as e:
        log.warning("yfinance full fetch failed for %s: %s", symbol, e)
        return {"close": [], "volume": [], "dates": []}


def _fetch_stock_snapshot(symbol: str) -> dict | None:
    """Blocking yfinance call — returns 1-day change and market cap."""
    try:
        tk = yf.Ticker(symbol)
        info = tk.info or {}
        hist = tk.history(period="5d")
        if hist.empty or len(hist) < 2:
            return None
        closes = hist["Close"].dropna().tolist()
        change_pct = round((closes[-1] - closes[-2]) / closes[-2] * 100, 2)
        market_cap = info.get("marketCap") or 0
        return {"change_pct": change_pct, "market_cap": market_cap}
    except Exception as e:
        log.debug("Snapshot failed for %s: %s", symbol, e)
        return None


# ── Risk-on / risk-off classification ────────────────────────────────

_RISK_ON_SECTORS  = {"Technology", "Consumer Discretionary", "Communication", "Financial"}
_RISK_OFF_SECTORS = {"Utilities", "Consumer Staples", "Healthcare", "Real Estate"}


def _rotation_signal(performances: dict[str, dict]) -> str:
    """Produce a human-readable rotation signal from 1-week sector changes."""
    risk_on_avg = 0.0
    risk_off_avg = 0.0
    on_count = off_count = 0

    for sector, data in performances.items():
        chg = data.get("change_1w")
        if chg is None:
            continue
        if sector in _RISK_ON_SECTORS:
            risk_on_avg += chg
            on_count += 1
        elif sector in _RISK_OFF_SECTORS:
            risk_off_avg += chg
            off_count += 1

    if on_count:
        risk_on_avg /= on_count
    if off_count:
        risk_off_avg /= off_count

    diff = risk_on_avg - risk_off_avg

    if diff > 1.5:
        return (
            "Risk-on \u2014 money flowing into tech and discretionary, "
            "out of utilities and staples"
        )
    if diff < -1.5:
        return (
            "Risk-off \u2014 money rotating into utilities, staples, "
            "and healthcare, away from growth"
        )
    return "Neutral \u2014 no strong rotation signal this week"


# ── Main class ───────────────────────────────────────────────────────

class SectorTracker:
    """On-demand sector rotation and market heatmap data."""

    # ── Sector performance ───────────────────────────────────────────

    async def get_sector_performance(self) -> dict:
        """Return performance for all 11 GICS sectors across multiple timeframes.

        Returns a dict keyed by sector name with change_1d/1w/1m/3m fields,
        plus ``strongest``, ``weakest``, and ``rotation_signal`` summary keys.
        """
        cached = _cache_get("sector_performance")
        if cached is not None:
            return cached

        # Fetch 6-month daily history for every ETF (longest timeframe we need).
        # A single 6mo fetch gives us enough data for all four windows.
        symbols = list(SECTOR_ETFS.values())
        histories: dict[str, list[float]] = {}

        tasks = [
            asyncio.to_thread(_fetch_etf_history, sym, "6mo")
            for sym in symbols
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for sym, res in zip(symbols, results):
            if isinstance(res, Exception):
                log.warning("ETF history error for %s: %s", sym, res)
                histories[sym] = []
            else:
                histories[sym] = res

        # Approximate trading days per window
        day_map = {"1d": 1, "1w": 5, "1m": 21, "3m": 63}

        performances: dict[str, dict] = {}
        best_sector = worst_sector = None
        best_1w = float("-inf")
        worst_1w = float("inf")

        for sector, etf in SECTOR_ETFS.items():
            prices = histories.get(etf, [])
            entry: dict[str, Any] = {"etf": etf}

            for label, days in day_map.items():
                entry[f"change_{label}"] = _pct_change(prices, days)

            performances[sector] = entry

            chg_1w = entry.get("change_1w")
            if chg_1w is not None:
                if chg_1w > best_1w:
                    best_1w = chg_1w
                    best_sector = sector
                if chg_1w < worst_1w:
                    worst_1w = chg_1w
                    worst_sector = sector

        result: dict[str, Any] = {
            **performances,
            "strongest": best_sector or "Unknown",
            "weakest": worst_sector or "Unknown",
            "rotation_signal": _rotation_signal(performances),
        }

        _cache_set("sector_performance", result)
        return result

    # ── Market heatmap ───────────────────────────────────────────────

    async def get_market_heatmap(self, n: int = 50) -> list[dict]:
        """Return top *n* S&P 500 stocks with sector, change %, and market cap.

        Designed to feed a treemap or heatmap visualization.
        """
        cache_key = f"market_heatmap_{n}"
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

        # Fetch snapshots in parallel
        targets = _SP500_TOP[:max(n, len(_SP500_TOP))]
        tasks = [
            asyncio.to_thread(_fetch_stock_snapshot, s["symbol"])
            for s in targets
        ]
        snapshots = await asyncio.gather(*tasks, return_exceptions=True)

        heatmap: list[dict] = []
        for info, snap in zip(targets, snapshots):
            if isinstance(snap, Exception) or snap is None:
                continue
            heatmap.append({
                "symbol":     info["symbol"],
                "name":       info["name"],
                "sector":     info["sector"],
                "change_pct": snap["change_pct"],
                "market_cap": snap["market_cap"],
            })

        # Sort descending by market cap, trim to requested size
        heatmap.sort(key=lambda x: x["market_cap"], reverse=True)
        heatmap = heatmap[:n]

        _cache_set(cache_key, heatmap)
        return heatmap

    # ── Sector rotation ──────────────────────────────────────────────

    async def get_sector_rotation(self) -> dict:
        """Compare sector performance across timeframes to identify rotation.

        Returns per-sector data plus a ``rotation_matrix`` that shows which
        sectors are accelerating or decelerating and an overall narrative.
        """
        cached = _cache_get("sector_rotation")
        if cached is not None:
            return cached

        perf = await self.get_sector_performance()

        rotation_matrix: dict[str, dict] = {}
        accelerating: list[str] = []
        decelerating: list[str] = []

        for sector, etf in SECTOR_ETFS.items():
            data = perf.get(sector, {})
            c1d = data.get("change_1d")
            c1w = data.get("change_1w")
            c1m = data.get("change_1m")
            c3m = data.get("change_3m")

            # Momentum = short-term vs long-term trend
            momentum = None
            if c1w is not None and c1m is not None:
                momentum = round(c1w - (c1m / 4), 2)  # weekly vs avg weekly over month

            trend = "neutral"
            if momentum is not None:
                if momentum > 0.5:
                    trend = "accelerating"
                    accelerating.append(sector)
                elif momentum < -0.5:
                    trend = "decelerating"
                    decelerating.append(sector)

            rotation_matrix[sector] = {
                "etf":       etf,
                "change_1d": c1d,
                "change_1w": c1w,
                "change_1m": c1m,
                "change_3m": c3m,
                "momentum":  momentum,
                "trend":     trend,
            }

        # Build narrative
        parts: list[str] = []
        if accelerating:
            parts.append(f"Accelerating: {', '.join(accelerating)}")
        if decelerating:
            parts.append(f"Decelerating: {', '.join(decelerating)}")
        if not parts:
            parts.append("No clear rotation trend detected")

        result = {
            "rotation_matrix": rotation_matrix,
            "accelerating":    accelerating,
            "decelerating":    decelerating,
            "narrative":       "; ".join(parts),
            "strongest":       perf.get("strongest", "Unknown"),
            "weakest":         perf.get("weakest", "Unknown"),
            "rotation_signal": perf.get("rotation_signal", ""),
        }

        _cache_set("sector_rotation", result)
        return result

    # ── Enhanced sectors (for MoneyFlowPanel) ─────────────────────────

    async def get_enhanced_sectors(self) -> dict:
        """Return enhanced sector data: streaks, volume, vs SPY, rotation arrows, historical flows."""
        cached = _cache_get("enhanced_sectors")
        if cached is not None:
            return cached

        # Fetch full history (close + volume + dates) for all sector ETFs + SPY
        all_etfs = list(SECTOR_ETFS.values()) + ["SPY"]
        tasks = [asyncio.to_thread(_fetch_etf_full, sym, "6mo") for sym in all_etfs]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        full_data: dict[str, dict] = {}
        for sym, res in zip(all_etfs, results):
            if isinstance(res, Exception):
                full_data[sym] = {"close": [], "volume": [], "dates": []}
            else:
                full_data[sym] = res

        spy = full_data.get("SPY", {"close": []})
        spy_closes = spy["close"]
        spy_1d = _pct_change(spy_closes, 1) if len(spy_closes) >= 2 else 0.0

        sectors_out: dict[str, dict] = {}
        for sector, etf in SECTOR_ETFS.items():
            fd = full_data.get(etf, {"close": [], "volume": [], "dates": []})
            closes = fd["close"]
            volumes = fd["volume"]
            dates = fd["dates"]

            change_1d = _pct_change(closes, 1)
            change_1w = _pct_change(closes, 5)

            # Streak: count consecutive days of same-direction moves
            streak = 0
            if len(closes) >= 2:
                for i in range(len(closes) - 1, 0, -1):
                    daily_ret = closes[i] - closes[i - 1]
                    if streak == 0:
                        streak = 1 if daily_ret >= 0 else -1
                    elif (daily_ret >= 0 and streak > 0) or (daily_ret < 0 and streak < 0):
                        streak += 1 if streak > 0 else -1
                    else:
                        break

            # Volume vs 20-day average
            vol_vs_avg = 1.0
            if len(volumes) >= 21 and volumes[-1] > 0:
                avg_20 = sum(volumes[-21:-1]) / 20
                if avg_20 > 0:
                    vol_vs_avg = round(volumes[-1] / avg_20, 2)

            # vs SPY relative strength
            vs_spy = round((change_1d or 0) - (spy_1d or 0), 2)

            # Classification
            if sector in _RISK_ON_SECTORS:
                classification = "cyclical"
            elif sector in _RISK_OFF_SECTORS:
                classification = "defensive"
            else:
                classification = "other"

            sectors_out[sector] = {
                "etf": etf,
                "change_1d": change_1d or 0,
                "change_1w": change_1w or 0,
                "streak": streak,
                "vs_spy": vs_spy,
                "volume_vs_avg": vol_vs_avg,
                "classification": classification,
            }

        # Rotation arrows
        cyc_avg = 0.0
        def_avg = 0.0
        cyc_n = def_n = 0
        for sector, d in sectors_out.items():
            if d["classification"] == "cyclical":
                cyc_avg += d["change_1d"]
                cyc_n += 1
            elif d["classification"] == "defensive":
                def_avg += d["change_1d"]
                def_n += 1
        if cyc_n:
            cyc_avg /= cyc_n
        if def_n:
            def_avg /= def_n

        rotation_arrows = []
        diff = cyc_avg - def_avg
        if abs(diff) > 0.3:
            if diff > 0:
                rotation_arrows.append({
                    "from": "Defensives", "to": "Cyclicals",
                    "magnitude": round(diff, 2), "signal": "risk_on",
                })
            else:
                rotation_arrows.append({
                    "from": "Cyclicals", "to": "Defensives",
                    "magnitude": round(abs(diff), 2), "signal": "risk_off",
                })

        # Historical flows (30 days per sector)
        historical_flows: dict[str, list[dict]] = {}
        for sector, etf in SECTOR_ETFS.items():
            fd = full_data.get(etf, {"close": [], "dates": []})
            closes = fd["close"]
            dates = fd["dates"]
            flows = []
            for i in range(1, len(closes)):
                chg = round((closes[i] - closes[i - 1]) / closes[i - 1] * 100, 2) if closes[i - 1] else 0
                flows.append({"date": dates[i] if i < len(dates) else "", "change": chg})
            historical_flows[sector] = flows[-30:]

        result = {
            "sectors": sectors_out,
            "rotation_arrows": rotation_arrows,
            "spy_change_1d": spy_1d or 0,
            "historical_flows": historical_flows,
        }

        _cache_set("enhanced_sectors", result)
        return result
