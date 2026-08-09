"""
Commodities Data Feed — Gold, Oil, Silver, Natural Gas, etc.

Uses yfinance commodity futures tickers (free, no key needed).
These are ETF/futures proxies that track commodity prices closely.

Tickers:
  GC=F  — Gold futures
  SI=F  — Silver futures
  CL=F  — Crude Oil (WTI) futures
  NG=F  — Natural Gas futures
  HG=F  — Copper futures
  PL=F  — Platinum futures
  ZC=F  — Corn futures
  ZW=F  — Wheat futures
  ZS=F  — Soybean futures

Also tracks commodity ETFs for easier access:
  GLD  — Gold ETF
  USO  — Oil ETF
  SLV  — Silver ETF
  UNG  — Natural Gas ETF
  DBA  — Agriculture ETF
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional, Callable

log = logging.getLogger("commodities-feed")

COMMODITIES = {
    "Gold": {"futures": "GC=F", "etf": "GLD", "unit": "$/oz"},
    "Silver": {"futures": "SI=F", "etf": "SLV", "unit": "$/oz"},
    "Crude Oil": {"futures": "CL=F", "etf": "USO", "unit": "$/bbl"},
    "Natural Gas": {"futures": "NG=F", "etf": "UNG", "unit": "$/MMBtu"},
    "Copper": {"futures": "HG=F", "etf": None, "unit": "$/lb"},
    "Platinum": {"futures": "PL=F", "etf": None, "unit": "$/oz"},
    "Corn": {"futures": "ZC=F", "etf": None, "unit": "c/bu"},
    "Wheat": {"futures": "ZW=F", "etf": None, "unit": "c/bu"},
}


async def get_commodity_prices() -> dict:
    """Fetch current prices for all tracked commodities.

    Returns:
        {
            "Gold": {"price": 2350.40, "change_pct": 0.8, "unit": "$/oz", "ticker": "GC=F"},
            "Silver": {...},
            ...
            "timestamp": 1234567890,
        }
    """
    import yfinance as yf

    tickers = [c["futures"] for c in COMMODITIES.values()]
    loop = asyncio.get_event_loop()

    try:
        data = await loop.run_in_executor(None, lambda: yf.download(tickers, period="2d", progress=False))
        if data.empty:
            return {"error": "No data", "timestamp": time.time()}
    except Exception as e:
        return {"error": str(e), "timestamp": time.time()}

    result = {}
    for name, cfg in COMMODITIES.items():
        ticker = cfg["futures"]
        try:
            if ticker in data["Close"].columns:
                closes = data["Close"][ticker].dropna()
            else:
                closes = data["Close"].dropna()

            if len(closes) >= 2:
                price = float(closes.iloc[-1])
                prev = float(closes.iloc[-2])
                change_pct = ((price - prev) / prev) * 100
            elif len(closes) == 1:
                price = float(closes.iloc[-1])
                change_pct = 0.0
            else:
                continue

            result[name] = {
                "price": round(price, 2),
                "change_pct": round(change_pct, 2),
                "unit": cfg["unit"],
                "ticker": ticker,
                "etf": cfg.get("etf"),
            }
        except Exception:
            pass

    result["timestamp"] = time.time()
    return result


async def get_commodity_history(commodity: str, period: str = "3mo") -> list[dict]:
    """Fetch historical prices for a commodity.

    Args:
        commodity: Name like "Gold" or ticker like "GC=F"
        period: yfinance period string

    Returns list of {date, price, change_pct}
    """
    import yfinance as yf

    # Resolve name to ticker
    ticker = commodity
    for name, cfg in COMMODITIES.items():
        if name.lower() == commodity.lower():
            ticker = cfg["futures"]
            break

    loop = asyncio.get_event_loop()
    try:
        stock = yf.Ticker(ticker)
        hist = await loop.run_in_executor(None, lambda: stock.history(period=period))
        if hist.empty:
            return []

        result = []
        prev = None
        for date, row in hist.iterrows():
            price = float(row["Close"])
            change = ((price - prev) / prev * 100) if prev else 0
            result.append({
                "date": str(date.date()),
                "price": round(price, 2),
                "change_pct": round(change, 2),
            })
            prev = price
        return result
    except Exception:
        return []
