"""
Short Interest + Dark Pool Tracker

Data sources (all free):
1. Yahoo Finance — short ratio, short % of float (via yfinance info)
2. FINRA — official bi-monthly short interest (delayed 2 weeks)
3. Chart Exchange-style daily short volume (from FINRA ADF)

Limitations: Short interest is inherently delayed. FINRA publishes
twice monthly. Yahoo's numbers come from the same source. Real-time
short interest (Ortex, S3) costs $100-300/mo. We accept the delay
and focus on extreme readings as signals.

This module is polled as part of the analysis toolkit, not as a
standalone feed. It enriches !analyze and !snap with short data.
"""

from __future__ import annotations

import logging

log = logging.getLogger("short-interest")


def get_short_data(ticker: str) -> dict:
    """Get short interest data from yfinance.

    Returns:
        {
            "short_pct_float": 0.15,       # 15% of float is short
            "short_ratio": 3.2,             # days to cover
            "short_interest": 45000000,     # total shares short
            "float_shares": 300000000,
            "signal": "ELEVATED",           # NORMAL / ELEVATED / EXTREME / SQUEEZE_RISK
            "description": "15% short float — elevated, watch for squeeze",
        }
    """
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker)
        info = stock.info

        short_pct = info.get("shortPercentOfFloat", 0) or 0
        short_ratio = info.get("shortRatio", 0) or 0
        short_interest = info.get("sharesShort", 0) or 0
        float_shares = info.get("floatShares", 0) or 0

        # Classify signal
        if short_pct >= 0.30:
            signal = "SQUEEZE_RISK"
            desc = f"{short_pct:.0%} short float — extreme short interest, squeeze candidate"
        elif short_pct >= 0.20:
            signal = "EXTREME"
            desc = f"{short_pct:.0%} short float — very high, bears are heavily positioned"
        elif short_pct >= 0.10:
            signal = "ELEVATED"
            desc = f"{short_pct:.0%} short float — elevated, watch for squeeze or continued pressure"
        elif short_pct >= 0.05:
            signal = "NORMAL"
            desc = f"{short_pct:.0%} short float — normal range"
        else:
            signal = "LOW"
            desc = f"{short_pct:.0%} short float — low, minimal bearish positioning"

        # Days to cover context
        if short_ratio > 5:
            desc += f". Days to cover: {short_ratio:.1f} (high — squeeze pressure)"
        elif short_ratio > 0:
            desc += f". Days to cover: {short_ratio:.1f}"

        return {
            "ticker": ticker,
            "short_pct_float": round(short_pct, 4),
            "short_ratio": round(short_ratio, 2),
            "short_interest": int(short_interest),
            "float_shares": int(float_shares),
            "signal": signal,
            "description": desc,
            # Yahoo SI is delayed / sometimes stale; agent must not call this VERIFIED
            "reliability": "PROBABLE",
            "source": "yfinance",
            "source_note": "Yahoo short %; confirm extreme readings vs FINRA bi-monthly before sizing",
        }

    except Exception as e:
        log.debug("Short data error for %s: %s", ticker, e)
        return {
            "ticker": ticker,
            "short_pct_float": 0,
            "short_ratio": 0,
            "short_interest": 0,
            "float_shares": 0,
            "signal": "NO_DATA",
            "description": "Short interest data unavailable",
        }
