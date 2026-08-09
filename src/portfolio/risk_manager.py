"""
Portfolio Risk Manager — Enforces position limits before order execution.

Rules:
1. Max 20% of equity in any single sector
2. Position size scaled by inverse correlation to existing positions
3. Hard drawdown limit: flatten everything at -10% portfolio drawdown
4. Max 5% of equity in any single position
5. Max 8 concurrent positions (concentration limit)

Wired into the paper trading engine as a pre-order gate.
"""

import logging
import threading
import time as _time
from dataclasses import dataclass
from typing import Optional

import numpy as np

log = logging.getLogger("risk-manager")

# ── Dynamic sector resolver ──────────────────────────────────────────

_sector_cache: dict[str, str] = {}
_sector_cache_lock = threading.Lock()
_corr_cache: dict[tuple[str, str], tuple[float, float]] = {}  # (corr, timestamp)
_CORR_TTL = 3600  # 1 hour

# ── Ticker-to-sector mapping (S&P 500 coverage) ──────────────────────

TICKER_SECTOR: dict[str, str] = {
    # Technology
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "GOOGL": "Technology", "GOOG": "Technology", "META": "Technology",
    "AVGO": "Technology", "ADBE": "Technology", "CRM": "Technology",
    "AMD": "Technology", "INTC": "Technology", "CSCO": "Technology",
    "ORCL": "Technology", "IBM": "Technology", "QCOM": "Technology",
    "TXN": "Technology", "MU": "Technology", "AMAT": "Technology",
    "NOW": "Technology", "INTU": "Technology", "SNPS": "Technology",
    "KLAC": "Technology", "LRCX": "Technology", "MRVL": "Technology",
    "PANW": "Technology", "CDNS": "Technology", "CRWD": "Technology",
    # Financial
    "JPM": "Financial", "BAC": "Financial", "WFC": "Financial",
    "GS": "Financial", "MS": "Financial", "C": "Financial",
    "BLK": "Financial", "SCHW": "Financial", "AXP": "Financial",
    "BRK-B": "Financial", "V": "Financial", "MA": "Financial",
    "PYPL": "Financial", "COF": "Financial", "USB": "Financial",
    # Energy
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy",
    "SLB": "Energy", "EOG": "Energy", "MPC": "Energy",
    "PSX": "Energy", "VLO": "Energy", "OXY": "Energy",
    # Healthcare
    "UNH": "Healthcare", "JNJ": "Healthcare", "LLY": "Healthcare",
    "PFE": "Healthcare", "ABBV": "Healthcare", "MRK": "Healthcare",
    "TMO": "Healthcare", "ABT": "Healthcare", "BMY": "Healthcare",
    "AMGN": "Healthcare", "GILD": "Healthcare", "ISRG": "Healthcare",
    # Consumer Discretionary
    "AMZN": "Consumer Discretionary", "TSLA": "Consumer Discretionary",
    "HD": "Consumer Discretionary", "NKE": "Consumer Discretionary",
    "MCD": "Consumer Discretionary", "SBUX": "Consumer Discretionary",
    "LOW": "Consumer Discretionary", "TJX": "Consumer Discretionary",
    # Consumer Staples
    "PG": "Consumer Staples", "KO": "Consumer Staples",
    "PEP": "Consumer Staples", "COST": "Consumer Staples",
    "WMT": "Consumer Staples", "PM": "Consumer Staples",
    "CL": "Consumer Staples", "MDLZ": "Consumer Staples",
    # Industrial
    "CAT": "Industrial", "DE": "Industrial", "UPS": "Industrial",
    "HON": "Industrial", "BA": "Industrial", "GE": "Industrial",
    "RTX": "Industrial", "LMT": "Industrial", "UNP": "Industrial",
    # Utilities
    "NEE": "Utilities", "DUK": "Utilities", "SO": "Utilities",
    "D": "Utilities", "AEP": "Utilities", "SRE": "Utilities",
    # Real Estate
    "AMT": "Real Estate", "PLD": "Real Estate", "CCI": "Real Estate",
    "EQIX": "Real Estate", "SPG": "Real Estate", "O": "Real Estate",
    # Communication
    "NFLX": "Communication", "DIS": "Communication", "CMCSA": "Communication",
    "T": "Communication", "VZ": "Communication", "TMUS": "Communication",
    # Materials
    "LIN": "Materials", "APD": "Materials", "SHW": "Materials",
    "FCX": "Materials", "NEM": "Materials", "ECL": "Materials",
    # ETFs (sector ETFs map to their sector)
    "SPY": "Index", "QQQ": "Technology", "IWM": "Index",
    "DIA": "Index", "XLK": "Technology", "XLF": "Financial",
    "XLE": "Energy", "XLV": "Healthcare", "XLI": "Industrial",
    "XLP": "Consumer Staples", "XLY": "Consumer Discretionary",
    "XLU": "Utilities", "XLRE": "Real Estate", "XLB": "Materials",
    "XLC": "Communication",
}


@dataclass
class RiskLimits:
    """Configurable risk limits per portfolio."""
    max_sector_pct: float = 0.20         # 20% max in any sector
    max_position_pct: float = 0.05       # 5% max in any single position
    max_positions: int = 0               # 0 = unlimited concurrent positions
    max_drawdown_pct: float = 0.10       # -10% drawdown = flatten everything
    min_correlation_scale: float = 0.3   # minimum scaling factor from correlation


@dataclass
class RiskCheck:
    """Result of a pre-order risk check."""
    allowed: bool
    reason: str = ""
    adjusted_qty: float = 0.0       # suggested qty after risk scaling
    sector: str = "Unknown"
    sector_exposure_pct: float = 0.0
    correlation_scale: float = 1.0
    drawdown_pct: float = 0.0


class PortfolioRiskManager:
    """Pre-order risk gate for the paper trading engine."""

    def __init__(self, limits: RiskLimits = None):
        self.limits = limits or RiskLimits()
        self._correlation_cache: dict[tuple[str, str], float] = {}

    def check_order(
        self,
        symbol: str,
        side: str,
        qty: float,
        price: float,
        portfolio: dict,
    ) -> RiskCheck:
        """Check if an order passes all risk limits.

        Args:
            symbol: ticker to trade
            side: 'buy' or 'sell'
            qty: requested shares
            price: current price
            portfolio: dict from PaperTrader.get_portfolio()

        Returns:
            RiskCheck with allowed=True and adjusted_qty, or allowed=False with reason.
        """
        # Sells always allowed (reducing risk)
        if side == "sell":
            return RiskCheck(allowed=True, adjusted_qty=qty)

        equity = portfolio.get("equity", 0)
        if equity <= 0:
            return RiskCheck(allowed=False, reason="No equity")

        positions = portfolio.get("positions", [])
        initial = portfolio.get("initial_balance", 100000)

        # --- 1. Drawdown circuit breaker ---
        drawdown_pct = (equity / initial - 1) if initial > 0 else 0
        if drawdown_pct <= -self.limits.max_drawdown_pct:
            return RiskCheck(
                allowed=False,
                reason=f"DRAWDOWN LIMIT: Portfolio at {drawdown_pct*100:+.1f}% "
                       f"(limit: {-self.limits.max_drawdown_pct*100:.0f}%). "
                       f"All new positions blocked. Close existing positions to recover.",
                drawdown_pct=drawdown_pct,
            )

        # --- 2. Max positions (0 = unlimited) ---
        open_count = len(positions)
        if self.limits.max_positions > 0 and open_count >= self.limits.max_positions:
            return RiskCheck(
                allowed=False,
                reason=f"MAX POSITIONS: {open_count}/{self.limits.max_positions} slots used. "
                       f"Close a position before opening a new one.",
            )

        # --- 3. Single position size limit ---
        order_value = qty * price
        position_pct = order_value / equity
        max_value = equity * self.limits.max_position_pct
        if position_pct > self.limits.max_position_pct:
            # Scale down to max
            adjusted_qty = max_value / price
            adjusted_qty = max(1, int(adjusted_qty))  # at least 1 share
            log.info("Position size capped: %s %.0f -> %.0f shares (%.1f%% -> %.1f%%)",
                     symbol, qty, adjusted_qty,
                     position_pct * 100, (adjusted_qty * price / equity) * 100)
            qty = adjusted_qty
            order_value = qty * price

        # --- 4. Sector exposure limit ---
        sector = self._resolve_sector(symbol)
        sector_value = order_value  # new order adds to sector
        for pos in positions:
            pos_sector = self._resolve_sector(pos.get("symbol", ""))
            if pos_sector == sector:
                sector_value += pos["qty"] * pos.get("current_price", pos["entry_price"])

        sector_pct = sector_value / equity
        if sector_pct > self.limits.max_sector_pct:
            # How much room is left in this sector?
            existing_sector = sector_value - order_value
            room = max(0, equity * self.limits.max_sector_pct - existing_sector)
            if room < price:
                return RiskCheck(
                    allowed=False,
                    reason=f"SECTOR LIMIT: {sector} at {(existing_sector/equity)*100:.1f}% "
                           f"(limit: {self.limits.max_sector_pct*100:.0f}%). "
                           f"Adding {symbol} would push to {sector_pct*100:.1f}%.",
                    sector=sector,
                    sector_exposure_pct=sector_pct,
                )
            # Scale down to fit
            adjusted_qty = max(1, int(room / price))
            log.info("Sector cap: %s %s %.0f -> %.0f shares", sector, symbol, qty, adjusted_qty)
            qty = adjusted_qty

        # --- 5. Correlation-aware sizing ---
        existing_symbols = [p["symbol"] for p in positions]
        if existing_symbols:
            avg_corr = self._avg_correlation(symbol, existing_symbols)
            # High correlation -> scale down. corr=1.0 -> scale=0.3, corr=0.0 -> scale=1.0
            corr_scale = max(
                self.limits.min_correlation_scale,
                1.0 - avg_corr * (1.0 - self.limits.min_correlation_scale)
            )
            scaled_qty = max(1, int(qty * corr_scale))
            if scaled_qty < qty:
                log.info("Correlation scaling: %s avg_corr=%.2f scale=%.2f, %.0f -> %.0f shares",
                         symbol, avg_corr, corr_scale, qty, scaled_qty)
                qty = scaled_qty
        else:
            avg_corr = 0.0
            corr_scale = 1.0

        return RiskCheck(
            allowed=True,
            adjusted_qty=qty,
            sector=sector,
            sector_exposure_pct=sector_value / equity if equity > 0 else 0,
            correlation_scale=corr_scale,
            drawdown_pct=drawdown_pct,
        )

    def _avg_correlation(self, symbol: str, existing: list[str]) -> float:
        """Average pairwise correlation between symbol and existing positions.

        Three-tier lookup (fast to slow):
        1. Cached real correlation (yfinance, TTL 1 hour)
        2. Sector-based estimate (fast, covers known + dynamically resolved tickers)
        3. Default 0.5 for truly unknown (shouldn't happen after sector resolution)
        """
        correlations = []
        uncached_pairs = []

        for sym in existing:
            pair = tuple(sorted([symbol.upper(), sym.upper()]))
            cached = _corr_cache.get(pair)
            if cached and (_time.time() - cached[1]) < _CORR_TTL:
                correlations.append(cached[0])
            else:
                uncached_pairs.append(sym)

        # For uncached pairs, use sector-based estimate
        new_sector = self._resolve_sector(symbol)
        for sym in uncached_pairs:
            existing_sector = self._resolve_sector(sym)
            if new_sector == existing_sector and new_sector != "Unknown":
                est = 0.75
            elif new_sector == "Index" or existing_sector == "Index":
                est = 0.50
            else:
                est = 0.25
            correlations.append(est)

            # Kick off background real correlation fetch
            pair = tuple(sorted([symbol.upper(), sym.upper()]))
            if pair not in _corr_cache:
                threading.Thread(
                    target=self._fetch_real_correlation,
                    args=(symbol.upper(), sym.upper()),
                    daemon=True,
                ).start()

        return float(np.mean(correlations)) if correlations else 0.0

    def _resolve_sector(self, symbol: str) -> str:
        """Resolve a ticker's sector. Checks hardcoded map first, then yfinance, caches result."""
        sym = symbol.upper()

        # Fast path: hardcoded map
        if sym in TICKER_SECTOR:
            return TICKER_SECTOR[sym]

        # Fast path: already resolved
        with _sector_cache_lock:
            if sym in _sector_cache:
                return _sector_cache[sym]

        # Slow path: look up via yfinance (runs in-thread, cached for future)
        try:
            import yfinance as yf
            ticker = yf.Ticker(sym)
            info = ticker.info
            sector = info.get("sector", "Unknown")
            if not sector or sector == "":
                sector = "Unknown"

            with _sector_cache_lock:
                _sector_cache[sym] = sector
            log.info("Resolved sector for %s: %s", sym, sector)
            return sector
        except Exception as e:
            log.debug("Sector resolution failed for %s: %s", sym, e)
            with _sector_cache_lock:
                _sector_cache[sym] = "Unknown"
            return "Unknown"

    def _fetch_real_correlation(self, sym_a: str, sym_b: str):
        """Background thread: compute real 30-day correlation between two tickers via yfinance."""
        pair = tuple(sorted([sym_a, sym_b]))
        try:
            import yfinance as yf
            data = yf.download([sym_a, sym_b], period="1mo", interval="1d", progress=False)
            if data.empty or len(data) < 10:
                return

            # Handle multi-level columns from yfinance
            closes = data.get("Close") if "Close" in data.columns.get_level_values(0) else data
            if closes is None or closes.empty:
                return

            if sym_a in closes.columns and sym_b in closes.columns:
                returns_a = closes[sym_a].pct_change().dropna()
                returns_b = closes[sym_b].pct_change().dropna()
                # Align
                common = returns_a.index.intersection(returns_b.index)
                if len(common) < 10:
                    return
                corr = float(np.corrcoef(
                    returns_a.loc[common].values,
                    returns_b.loc[common].values,
                )[0, 1])

                _corr_cache[pair] = (corr, _time.time())
                log.info("Real correlation %s/%s: %.3f", sym_a, sym_b, corr)
        except Exception as e:
            log.debug("Correlation fetch failed %s/%s: %s", sym_a, sym_b, e)

    def get_sector_breakdown(self, portfolio: dict) -> dict[str, dict]:
        """Get current sector exposure breakdown, decomposing ETFs into constituents."""
        equity = portfolio.get("equity", 1)
        positions = portfolio.get("positions", [])

        # Try ETF-aware decomposition first
        try:
            from .etf_overlap import decompose_portfolio
            decomposed = decompose_portfolio(positions)
            if decomposed.get("effective_sectors"):
                sectors = decomposed["effective_sectors"]
                return {
                    sector: {
                        "value": round(val, 2),
                        "pct": round(val / equity * 100, 2),
                        "limit_pct": self.limits.max_sector_pct * 100,
                        "at_limit": val / equity >= self.limits.max_sector_pct,
                    }
                    for sector, val in sorted(sectors.items(), key=lambda x: -x[1])
                }
        except Exception:
            pass

        # Fallback: simple per-position sector lookup
        sectors: dict[str, float] = {}
        for pos in positions:
            sector = self._resolve_sector(pos.get("symbol", ""))
            value = pos["qty"] * pos.get("current_price", pos["entry_price"])
            sectors[sector] = sectors.get(sector, 0) + value

        return {
            sector: {
                "value": round(val, 2),
                "pct": round(val / equity * 100, 2),
                "limit_pct": self.limits.max_sector_pct * 100,
                "at_limit": val / equity >= self.limits.max_sector_pct,
            }
            for sector, val in sorted(sectors.items(), key=lambda x: -x[1])
        }

    def should_flatten(self, portfolio: dict) -> bool:
        """Check if drawdown limit is breached and all positions should be closed."""
        equity = portfolio.get("equity", 0)
        initial = portfolio.get("initial_balance", 100000)
        if initial <= 0:
            return False
        drawdown = equity / initial - 1
        return drawdown <= -self.limits.max_drawdown_pct
