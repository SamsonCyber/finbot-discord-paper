"""
Daily Digest — Morning summary of your watchlist.

Generates at market open: overnight changes, signal scores, upcoming earnings.
Delivered via notification center + push + Discord.
"""

import time
from typing import Dict, List
from pathlib import Path


DATA_DIR = Path("data/digests")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def generate_digest(user_id: int) -> str:
    """Generate a daily digest for a user based on their watchlist."""
    try:
        # Load user's watchlist
        from server import _load_watchlists
        wl = _load_watchlists(user_id)
        tickers = wl.get('Default', [])[:10]

        if not tickers:
            return "No tickers in your watchlist. Add some to get daily digests."

        import yfinance as yf

        lines = ["Morning Market Brief"]
        lines.append("")

        movers = []
        signals = []

        for sym in tickers:
            try:
                t = yf.Ticker(sym)
                hist = t.history(period="2d")
                if len(hist) >= 2:
                    prev = float(hist['Close'].iloc[-2])
                    curr = float(hist['Close'].iloc[-1])
                    change = (curr - prev) / prev * 100
                    movers.append((sym, curr, change))
            except Exception:
                continue

        if movers:
            movers.sort(key=lambda x: abs(x[2]), reverse=True)
            lines.append("Watchlist:")
            for sym, price, change in movers:
                arrow = "+" if change >= 0 else ""
                lines.append(f"  {sym}: ${price:.2f} ({arrow}{change:.1f}%)")

        # Check calibration status
        # Intentional: CACHE_DIR path only (not research exec / pickle).
        from src.backtesting.calibration import CACHE_DIR
        calibrated = []
        for sym in tickers:
            cal_file = CACHE_DIR / f"{sym}.json"
            if cal_file.exists():
                calibrated.append(sym)

        if calibrated:
            lines.append(f"\n{len(calibrated)}/{len(tickers)} tickers calibrated.")
        else:
            lines.append("\nNo tickers calibrated yet. Run calibration for better signals.")

        return "\n".join(lines)
    except Exception as e:
        return f"Digest generation failed: {type(e).__name__}"


def was_sent_today(user_id: int) -> bool:
    """Check if digest was already sent today."""
    marker = DATA_DIR / f"user_{user_id}_last.txt"
    if marker.exists():
        last = marker.read_text().strip()
        today = time.strftime("%Y-%m-%d")
        return last == today
    return False


def mark_sent(user_id: int):
    """Mark that digest was sent today."""
    marker = DATA_DIR / f"user_{user_id}_last.txt"
    marker.write_text(time.strftime("%Y-%m-%d"))
