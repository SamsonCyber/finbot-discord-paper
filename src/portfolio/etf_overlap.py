"""
ETF Overlap Calculator — Decomposes ETFs into constituent holdings for
accurate correlation and sector exposure at the portfolio level.

When a portfolio holds QQQ + ARKK + individual NVDA shares, the system
needs to know that NVDA exposure is actually:
  QQQ weight (8.4%) * QQQ position + ARKK weight (0%) + direct NVDA shares

This module:
1. Fetches ETF holdings and sector weightings via yfinance
2. Decomposes ETF positions into synthetic stock exposure
3. Computes pairwise overlap between ETFs (shared holdings)
4. Provides effective sector exposure that sees through ETFs
5. Caches results (holdings change slowly — refresh daily)
"""

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger("etf-overlap")

_holdings_cache: dict[str, dict] = {}  # symbol -> {holdings, sectors, fetched_at}
_CACHE_TTL = 86400  # 24 hours — holdings barely change intraday
_cache_lock = threading.Lock()

# Known ETFs (not exhaustive — any unknown ticker gets checked via yfinance)
KNOWN_ETFS = {
    "SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "VEA", "VWO", "EFA",
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLRE", "XLB", "XLC",
    "ARKK", "ARKW", "ARKG", "ARKF", "ARKQ",
    "SMH", "SOXX", "IGV", "HACK", "SKYY",
    "GLD", "SLV", "USO", "TLT", "HYG", "LQD",
    "VNQ", "IYR", "SCHD", "VIG", "DVY",
    "XBI", "IBB", "BITO",
}

# yfinance sector key -> our canonical sector name
SECTOR_KEY_MAP = {
    "technology": "Technology",
    "consumer_cyclical": "Consumer Discretionary",
    "consumer_defensive": "Consumer Staples",
    "communication_services": "Communication",
    "financial_services": "Financial",
    "healthcare": "Healthcare",
    "industrials": "Industrial",
    "energy": "Energy",
    "utilities": "Utilities",
    "realestate": "Real Estate",
    "basic_materials": "Materials",
}


@dataclass
class ETFHoldings:
    """Parsed ETF holdings data."""
    symbol: str
    is_etf: bool = False
    # Top holdings: {ticker: weight} e.g. {"NVDA": 0.084, "AAPL": 0.076}
    holdings: dict[str, float] = field(default_factory=dict)
    # Sector breakdown: {sector: weight} e.g. {"Technology": 0.50}
    sectors: dict[str, float] = field(default_factory=dict)
    total_holdings_coverage: float = 0.0  # how much of the ETF the top holdings represent
    fetched_at: float = 0.0


def is_etf(symbol: str) -> bool:
    """Quick check if a symbol is likely an ETF."""
    sym = symbol.upper()
    if sym in KNOWN_ETFS:
        return True
    # Heuristic: try to check from cache
    with _cache_lock:
        cached = _holdings_cache.get(sym)
        if cached:
            return cached.get("is_etf", False)
    return False


def get_holdings(symbol: str) -> ETFHoldings:
    """Get ETF holdings with caching. Returns empty for non-ETFs."""
    sym = symbol.upper()

    # Check cache
    with _cache_lock:
        cached = _holdings_cache.get(sym)
        if cached and (time.time() - cached.get("fetched_at", 0)) < _CACHE_TTL:
            return ETFHoldings(
                symbol=sym,
                is_etf=cached["is_etf"],
                holdings=cached.get("holdings", {}),
                sectors=cached.get("sectors", {}),
                total_holdings_coverage=cached.get("coverage", 0),
                fetched_at=cached["fetched_at"],
            )

    # Fetch from yfinance
    result = _fetch_holdings(sym)

    # Cache result
    with _cache_lock:
        _holdings_cache[sym] = {
            "is_etf": result.is_etf,
            "holdings": result.holdings,
            "sectors": result.sectors,
            "coverage": result.total_holdings_coverage,
            "fetched_at": time.time(),
        }

    return result


def _fetch_holdings(symbol: str) -> ETFHoldings:
    """Fetch ETF holdings from yfinance."""
    try:
        import yfinance as yf
        ticker = yf.Ticker(symbol)

        try:
            fd = ticker.funds_data
        except Exception:
            return ETFHoldings(symbol=symbol, is_etf=False)

        if fd is None:
            return ETFHoldings(symbol=symbol, is_etf=False)

        # Top holdings
        holdings = {}
        coverage = 0.0
        try:
            th = fd.top_holdings
            if th is not None and not th.empty:
                for sym, row in th.iterrows():
                    weight = float(row.get("Holding Percent", 0))
                    if weight > 0:
                        holdings[str(sym).upper()] = weight
                        coverage += weight
        except Exception as e:
            log.debug("Holdings parse error for %s: %s", symbol, e)

        # Sector weightings
        sectors = {}
        try:
            sw = fd.sector_weightings
            if sw and isinstance(sw, dict):
                for key, weight in sw.items():
                    canonical = SECTOR_KEY_MAP.get(key, key)
                    if weight > 0:
                        sectors[canonical] = float(weight)
        except Exception as e:
            log.debug("Sector parse error for %s: %s", symbol, e)

        is_etf = bool(holdings or sectors)
        if is_etf:
            log.info("ETF %s: %d holdings (%.1f%% coverage), %d sectors",
                     symbol, len(holdings), coverage * 100, len(sectors))

        return ETFHoldings(
            symbol=symbol,
            is_etf=is_etf,
            holdings=holdings,
            sectors=sectors,
            total_holdings_coverage=coverage,
            fetched_at=time.time(),
        )

    except Exception as e:
        log.debug("ETF fetch failed for %s: %s", symbol, e)
        return ETFHoldings(symbol=symbol, is_etf=False)


def compute_overlap(etf_a: str, etf_b: str) -> dict:
    """Compute overlap between two ETFs.

    Returns:
        overlap_pct: percentage of shared holdings by weight
        shared_holdings: list of {ticker, weight_a, weight_b}
        sector_overlap: {sector: min(weight_a, weight_b)}
    """
    ha = get_holdings(etf_a)
    hb = get_holdings(etf_b)

    if not ha.is_etf or not hb.is_etf:
        return {"overlap_pct": 0, "shared_holdings": [], "sector_overlap": {}}

    # Holding overlap: sum of min(weight_a, weight_b) for shared tickers
    shared = []
    overlap_weight = 0.0
    for ticker, weight_a in ha.holdings.items():
        if ticker in hb.holdings:
            weight_b = hb.holdings[ticker]
            overlap = min(weight_a, weight_b)
            overlap_weight += overlap
            shared.append({
                "ticker": ticker,
                "weight_a": round(weight_a * 100, 2),
                "weight_b": round(weight_b * 100, 2),
                "overlap": round(overlap * 100, 2),
            })

    shared.sort(key=lambda x: -x["overlap"])

    # Sector overlap
    sector_overlap = {}
    all_sectors = set(list(ha.sectors.keys()) + list(hb.sectors.keys()))
    for sector in all_sectors:
        wa = ha.sectors.get(sector, 0)
        wb = hb.sectors.get(sector, 0)
        if wa > 0 and wb > 0:
            sector_overlap[sector] = {
                "weight_a": round(wa * 100, 1),
                "weight_b": round(wb * 100, 1),
                "overlap": round(min(wa, wb) * 100, 1),
            }

    return {
        "etf_a": etf_a.upper(),
        "etf_b": etf_b.upper(),
        "overlap_pct": round(overlap_weight * 100, 2),
        "shared_holdings": shared,
        "shared_count": len(shared),
        "sector_overlap": sector_overlap,
    }


def decompose_portfolio(positions: list[dict]) -> dict:
    """Decompose a portfolio into effective stock-level and sector-level exposure.

    Looks through ETF positions to reveal true underlying exposure.

    Args:
        positions: list of {symbol, qty, entry_price, current_price}

    Returns:
        effective_stocks: {ticker: dollar_exposure} including ETF decomposition
        effective_sectors: {sector: dollar_exposure}
        etf_details: per-ETF breakdown
        overlap_warnings: pairs of ETFs with >30% overlap
    """
    effective_stocks: dict[str, float] = {}
    effective_sectors: dict[str, float] = {}
    etf_details: dict[str, dict] = {}
    total_value = 0.0

    for pos in positions:
        sym = pos.get("symbol", "").upper()
        value = pos.get("qty", 0) * pos.get("current_price", pos.get("entry_price", 0))
        total_value += value

        holdings_data = get_holdings(sym)

        if holdings_data.is_etf and holdings_data.holdings:
            # Decompose ETF into constituent stocks
            for ticker, weight in holdings_data.holdings.items():
                stock_exposure = value * weight
                effective_stocks[ticker] = effective_stocks.get(ticker, 0) + stock_exposure

            # Remaining (not covered by top holdings) goes as "ETF_other"
            uncovered = value * (1 - holdings_data.total_holdings_coverage)
            if uncovered > 0:
                effective_stocks[f"{sym}_other"] = uncovered

            # Sector exposure from ETF
            for sector, weight in holdings_data.sectors.items():
                sector_exposure = value * weight
                effective_sectors[sector] = effective_sectors.get(sector, 0) + sector_exposure

            etf_details[sym] = {
                "value": round(value, 2),
                "holdings_count": len(holdings_data.holdings),
                "coverage_pct": round(holdings_data.total_holdings_coverage * 100, 1),
                "top_3": sorted(holdings_data.holdings.items(), key=lambda x: -x[1])[:3],
            }
        else:
            # Direct stock position
            effective_stocks[sym] = effective_stocks.get(sym, 0) + value
            # Sector from risk_manager's resolver will handle this

    # Check for ETF overlap warnings
    overlap_warnings = []
    etf_symbols = list(etf_details.keys())
    for i in range(len(etf_symbols)):
        for j in range(i + 1, len(etf_symbols)):
            overlap = compute_overlap(etf_symbols[i], etf_symbols[j])
            if overlap["overlap_pct"] > 30:
                overlap_warnings.append({
                    "pair": f"{etf_symbols[i]}/{etf_symbols[j]}",
                    "overlap_pct": overlap["overlap_pct"],
                    "shared_count": overlap["shared_count"],
                })

    # Sort by exposure
    effective_stocks = dict(sorted(effective_stocks.items(), key=lambda x: -x[1]))

    return {
        "effective_stocks": {k: round(v, 2) for k, v in effective_stocks.items()},
        "effective_sectors": {k: round(v, 2) for k, v in effective_sectors.items()},
        "total_value": round(total_value, 2),
        "etf_count": len(etf_details),
        "etf_details": etf_details,
        "overlap_warnings": overlap_warnings,
    }
