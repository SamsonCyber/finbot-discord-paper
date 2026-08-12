"""
Value Factor — Book-to-Price Signal (Kakushadze & Serur 2018, Strategy 3.3)

The only proven risk premium alongside momentum. Value and momentum are
negatively correlated (Asness et al. 2013), so combining them improves
the composite signal's Sharpe ratio.

Signal: Rank stocks by Book/Price ratio.
    High B/P (cheap) → BUY signal
    Low B/P (expensive) → SELL signal

In single-stock mode (Raven's default), we compare the ticker's B/P
to its own historical percentile and to sector peers.

Data sources: Alpaca fundamentals endpoint or fallback to cached values.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

CACHE_DIR = Path.home() / ".secrets" / "value_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_TTL = 86400  # 24 hours — fundamentals don't change intraday


@dataclass
class ValueReading:
    book_to_price: float        # B/P ratio (higher = cheaper)
    bp_percentile: float        # 0-1, where B/P sits vs its history
    pe_ratio: float             # Price/Earnings (lower = cheaper, 0 if unavailable)
    signal: str                 # "DEEP_VALUE" / "VALUE" / "NEUTRAL" / "EXPENSIVE" / "VERY_EXPENSIVE"
    score: float                # -1 to +1 directional score for composite
    sector: str                 # GICS sector for context


class ValueTracker:
    """
    Tracks value factor for a single ticker.

    Unlike microstructure models that update per-tick, fundamental value
    changes slowly. We fetch once per session and cache for 24h.
    """

    # Sector median B/P ratios (approximate, updated periodically)
    # Used when we can't compute cross-sectional rank
    SECTOR_MEDIAN_BP: Final[dict[str, float]] = {
        "Technology": 0.12,
        "Healthcare": 0.18,
        "Financials": 0.85,
        "Consumer Discretionary": 0.22,
        "Consumer Staples": 0.30,
        "Industrials": 0.28,
        "Energy": 0.45,
        "Materials": 0.35,
        "Utilities": 0.55,
        "Real Estate": 0.50,
        "Communication Services": 0.20,
    }

    def __init__(self, symbol: str = ""):
        self._symbol = symbol.upper()
        self._last = ValueReading(0, 0.5, 0, "NEUTRAL", 0.0, "Unknown")
        self._bp_history: list = []
        self._loaded = False

    def update(self, price: float, fundamentals: dict = None) -> ValueReading:
        """
        Update value signal.

        Args:
            price: current stock price
            fundamentals: dict with optional keys:
                - book_value_per_share: float
                - pe_ratio: float
                - sector: str
                - historical_bp: list[float] (quarterly B/P history)
        """
        if fundamentals is None:
            fundamentals = self._load_cached()

        book_per_share = fundamentals.get("book_value_per_share", 0)
        pe = fundamentals.get("pe_ratio", 0)
        sector = fundamentals.get("sector", "Unknown")
        hist_bp = fundamentals.get("historical_bp", [])

        # Compute Book/Price
        if book_per_share > 0 and price > 0:
            bp = book_per_share / price
        else:
            bp = 0.0

        # Historical percentile
        if hist_bp:
            self._bp_history = hist_bp
        if bp > 0 and self._bp_history:
            below = sum(1 for h in self._bp_history if h <= bp)
            bp_pctl = below / len(self._bp_history)
        elif bp > 0 and sector in self.SECTOR_MEDIAN_BP:
            median = self.SECTOR_MEDIAN_BP[sector]
            ratio = bp / median
            bp_pctl = min(ratio / 2.0, 1.0)
        else:
            bp_pctl = 0.5

        # Signal classification
        if bp_pctl > 0.80:
            signal = "DEEP_VALUE"
            score = 1.0
        elif bp_pctl > 0.60:
            signal = "VALUE"
            score = 0.5
        elif bp_pctl < 0.20:
            signal = "VERY_EXPENSIVE"
            score = -1.0
        elif bp_pctl < 0.40:
            signal = "EXPENSIVE"
            score = -0.5
        else:
            signal = "NEUTRAL"
            score = 0.0

        # PE confirmation: very high PE reinforces "expensive"
        if pe > 0:
            if pe > 50 and score >= 0:
                score -= 0.2
            elif pe < 10 and score <= 0:
                score += 0.2

        score = max(-1.0, min(1.0, score))

        self._last = ValueReading(
            book_to_price=round(bp, 4),
            bp_percentile=round(bp_pctl, 3),
            pe_ratio=round(pe, 2),
            signal=signal,
            score=score,
            sector=sector,
        )
        return self._last

    def _load_cached(self) -> dict:
        """Load cached fundamentals for this symbol."""
        if not self._symbol:
            return {}
        from src.input_guard import safe_ticker
        cache_file = CACHE_DIR / f"{safe_ticker(self._symbol)}.json"
        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text())
                if time.time() - data.get("cached_at", 0) < CACHE_TTL:
                    return data
            except (json.JSONDecodeError, KeyError):
                pass
        return {}

    def cache_fundamentals(self, fundamentals: dict):
        """Save fundamentals to disk cache."""
        if not self._symbol:
            return
        from src.input_guard import safe_ticker
        fundamentals["cached_at"] = time.time()
        cache_file = CACHE_DIR / f"{safe_ticker(self._symbol)}.json"
        cache_file.write_text(json.dumps(fundamentals, indent=2))

    @property
    def current(self) -> ValueReading:
        return self._last
