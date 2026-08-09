"""
Insider Trade Tracker — SEC Form 4 Filings via Financial Datasets API.

Monitors real-time Form 4 filings for CEO, CFO, and Director transactions
on watchlist tickers. Complements the existing InstitutionalTracker (13F)
with daily-granularity insider activity instead of quarterly positions.

Data source: financialdatasets.ai API (SEC Form 4, real-time)

Alert types:
    INSIDER_BUY    — officer/director purchased shares (open market)
    INSIDER_SELL   — officer/director sold shares
    LARGE_BUY      — purchase > $500K (high-conviction signal)
    LARGE_SELL     — sale > $1M
    CLUSTER_BUY    — 3+ insiders bought within 7 days (strongest signal)

Architecture:
    InsiderTradeTracker.start() → async polling loop (default 15 min)
    Each cycle: fetch Form 4s → diff vs cache → callback(alert)
    Cache: data/insider_trades_cache.json
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Callable, Optional

import httpx

log = logging.getLogger("insider-trades")

# ── Configuration ──────────────────────────────────────────────────

API_BASE = "https://api.financialdatasets.ai"
LARGE_BUY_THRESHOLD = 500_000    # $500K+ = notable buy
LARGE_SELL_THRESHOLD = 1_000_000  # $1M+ = notable sell
CLUSTER_WINDOW_DAYS = 7           # days to look back for cluster detection
CLUSTER_MIN_INSIDERS = 3          # minimum unique insiders for cluster alert


# ── Cache ──────────────────────────────────────────────────────────

def _cache_path() -> Path:
    candidates = [
        Path(__file__).resolve().parent.parent.parent / "data" / "insider_trades_cache.json",
        Path("data") / "insider_trades_cache.json",
    ]
    for p in candidates:
        if p.parent.exists():
            return p
    return Path(__file__).resolve().parent / "insider_trades_cache.json"


def _load_cache() -> dict:
    """Load cached trades. Structure: {symbol: [trade_dicts]}"""
    path = _cache_path()
    if path.exists():
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError) as e:
            log.warning("Insider cache load error: %s", e)
    return {}


def _save_cache(cache: dict):
    path = _cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, indent=2))
    except OSError as e:
        log.warning("Insider cache save error: %s", e)


# ── API Client ─────────────────────────────────────────────────────

def _get_api_key() -> str:
    """Load API key from env or secrets file."""
    key = os.environ.get("FINANCIAL_DATASETS_API_KEY", "")
    if key:
        return key
    # Try secrets file
    secrets_path = Path.home() / ".secrets" / "financial_datasets_api_key.txt"
    if secrets_path.exists():
        return secrets_path.read_text().strip()
    return ""


async def _fetch_insider_trades(
    client: httpx.AsyncClient,
    symbol: str,
    api_key: str,
    start_date: str = "",
) -> list[dict]:
    """
    Fetch insider trades for a symbol from Financial Datasets API.

    Returns list of trade dicts with keys:
        ticker, name, title, transaction_date, transaction_type,
        shares, price_per_share, total_value, shares_owned_after
    """
    if not api_key:
        return []

    params = {"ticker": symbol, "limit": 50}
    if start_date:
        params["filing_date_gte"] = start_date

    headers = {"X-API-Key": api_key}

    try:
        resp = await client.get(
            f"{API_BASE}/insider-trades/",
            params=params,
            headers=headers,
        )
        if resp.status_code == 301:
            # Follow redirect (trailing slash)
            location = resp.headers.get("location", "")
            if location:
                resp = await client.get(location, headers=headers)
        if resp.status_code == 200:
            data = resp.json()
            return data.get("insider_trades", [])
        elif resp.status_code == 401:
            log.warning("Insider trades API: invalid API key")
            return []
        elif resp.status_code == 429:
            log.debug("Insider trades API: rate limited")
            return []
        else:
            log.debug("Insider trades API %d for %s", resp.status_code, symbol)
            return []
    except Exception as e:
        log.debug("Insider trades fetch error for %s: %s", symbol, e)
        return []


# ── Trade Classification ───────────────────────────────────────────

def _is_open_market_buy(tx_type: str) -> bool:
    """Check if transaction type represents an open-market purchase."""
    tx = tx_type.upper()
    # Open market purchases only. Exclude exercises, grants, gifts, withholdings.
    return tx in ("P", "PURCHASE", "BUY", "P-PURCHASE",
                  "OPEN MARKET PURCHASE", "PURCHASE OF EQUITY SECURITIES")


def _is_open_market_sell(tx_type: str) -> bool:
    """Check if transaction type represents an open-market sale."""
    tx = tx_type.upper()
    return tx in ("S", "SALE", "SELL", "S-SALE",
                  "OPEN MARKET SALE", "SALE OF EQUITY SECURITIES")


def _classify_trade(trade: dict) -> str:
    """Classify a single insider trade into an alert type."""
    tx_type = trade.get("transaction_type") or ""
    total_value = abs(trade.get("transaction_value") or 0)

    if _is_open_market_buy(tx_type):
        if total_value >= LARGE_BUY_THRESHOLD:
            return "LARGE_BUY"
        return "INSIDER_BUY"
    elif _is_open_market_sell(tx_type):
        if total_value >= LARGE_SELL_THRESHOLD:
            return "LARGE_SELL"
        return "INSIDER_SELL"
    # Skip exercises, grants, gifts, withholdings — not informative signals
    return ""


def _make_trade_id(trade: dict) -> str:
    """Unique ID for dedup: name + date + shares + type."""
    name = (trade.get("name") or "unknown").strip()
    date = trade.get("transaction_date") or trade.get("filing_date") or ""
    shares = trade.get("transaction_shares") or 0
    tx_type = trade.get("transaction_type") or ""
    return f"{name}|{date}|{shares}|{tx_type}"


def _detect_cluster(trades: list[dict], window_days: int = CLUSTER_WINDOW_DAYS) -> bool:
    """Detect cluster buying: 3+ unique insiders buying within window."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=window_days)
    recent_buyers = set()

    for t in trades:
        tx_type = t.get("transaction_type") or ""
        if not _is_open_market_buy(tx_type):
            continue

        date_str = t.get("transaction_date") or t.get("filing_date") or ""
        try:
            tx_date = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            continue

        if tx_date >= cutoff:
            recent_buyers.add((t.get("name") or "").strip().upper())

    return len(recent_buyers) >= CLUSTER_MIN_INSIDERS


# ── PEAD + Insider Combo Detection ─────────────────────────────────

def _check_pead_combo(symbol: str, insider_alert: dict) -> dict | None:
    """Check if a stock with insider buying also has a PEAD signal.

    When insiders buy AND the company recently beat earnings, both
    information sources agree: bullish. This combo fires ~2-3x/year
    per stock and is the highest-conviction free signal available.
    """
    if insider_alert.get("alert_type") not in ("INSIDER_BUY", "LARGE_BUY"):
        return None

    try:
        import yfinance as yf
        stock = yf.Ticker(symbol)
        quarterly = getattr(stock, 'quarterly_earnings', None)
        if quarterly is None or len(quarterly) == 0:
            return None

        last = quarterly.iloc[-1]
        actual = float(last.iloc[0]) if hasattr(last, 'iloc') else 0
        estimate = float(last.iloc[1]) if hasattr(last, 'iloc') and len(last) > 1 else 0
        if estimate == 0:
            return None

        surprise_pct = ((actual - estimate) / abs(estimate)) * 100
        idx = quarterly.index[-1]
        if hasattr(idx, 'to_pydatetime'):
            from datetime import datetime as dt
            days_since = (dt.now() - idx.to_pydatetime().replace(tzinfo=None)).days
        else:
            days_since = 999

        # PEAD fires on >5% surprise within 60 days
        if abs(surprise_pct) < 5 or days_since > 60:
            return None

        # Earnings beat + insider buying = strong combo
        if surprise_pct > 0:
            strength = "STRONG"
            signal_text = f"Earnings BEAT {surprise_pct:+.1f}% + insider buying"
        else:
            # Earnings miss but insiders buying = contrarian
            strength = "CONTRARIAN"
            signal_text = f"Earnings MISS {surprise_pct:+.1f}% but insiders buying"

        return {
            "source_type": "insider_trade",
            "symbol": symbol,
            "alert_type": "CLUSTER_BUY",
            "insider_name": f"PEAD+Insider Combo ({strength})",
            "insider_title": signal_text,
            "transaction_date": insider_alert.get("transaction_date", ""),
            "shares": insider_alert.get("shares", 0),
            "price_per_share": insider_alert.get("price_per_share", 0),
            "total_value": insider_alert.get("total_value", 0),
            "shares_owned_after": 0,
            "timestamp": time.time(),
        }

    except Exception as e:
        log.debug("PEAD combo check failed for %s: %s", symbol, e)
        return None


# ── Main Tracker ───────────────────────────────────────────────────

class InsiderTradeTracker:
    """Polls Financial Datasets API for insider trades on watchlist symbols."""

    def __init__(
        self,
        symbols: list[str],
        on_trade: Optional[Callable[[dict], None]] = None,
        poll_interval: int = 900,  # 15 minutes
    ):
        self.symbols = [s.upper() for s in symbols][:50]
        self.on_trade = on_trade
        self.poll_interval = poll_interval
        self._running = False
        self._client: httpx.AsyncClient | None = None
        self._cache: dict = {}
        self._api_key = ""

    async def start(self):
        """Start the insider trade tracking loop."""
        self._running = True
        self._api_key = _get_api_key()
        if not self._api_key:
            log.warning("No Financial Datasets API key. Falling back to SEC EDGAR (free).")
            self._use_edgar = True
        else:
            self._use_edgar = False

        self._client = httpx.AsyncClient(timeout=30)
        self._cache = _load_cache()

        log.info(
            "InsiderTradeTracker starting for %d symbols",
            len(self.symbols),
        )
        await self._poll_loop()

    def stop(self):
        self._running = False

    def update_symbols(self, symbols: list[str]):
        """Live-update the watchlist."""
        self.symbols = [s.upper() for s in symbols][:50]

    async def _poll_loop(self):
        """Main polling loop."""
        await asyncio.sleep(10)  # let other feeds start first
        while self._running:
            try:
                if self._use_edgar:
                    await self._check_all_symbols_edgar()
                else:
                    await self._check_all_symbols()
            except Exception as e:
                log.warning("Insider trade scan error: %s", e)
            await asyncio.sleep(self.poll_interval)

    async def _check_all_symbols(self):
        """Fetch insider trades for all watchlist symbols."""
        # Look back 30 days for trades
        start_date = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d")

        for symbol in self.symbols:
            try:
                trades = await _fetch_insider_trades(
                    self._client, symbol, self._api_key, start_date
                )
                if not trades:
                    continue

                # Get previously seen trade IDs
                cached_ids = set(self._cache.get(symbol, {}).get("seen_ids", []))

                new_trades = []
                for t in trades:
                    tid = _make_trade_id(t)
                    if tid not in cached_ids:
                        new_trades.append(t)
                        cached_ids.add(tid)

                # Emit alerts for new trades
                for t in new_trades:
                    alert_type = _classify_trade(t)
                    if not alert_type:
                        continue

                    alert = {
                        "source_type": "insider_trade",
                        "symbol": symbol,
                        "alert_type": alert_type,
                        "insider_name": (t.get("name") or "Unknown").strip(),
                        "insider_title": (t.get("title") or "").strip(),
                        "transaction_type": t.get("transaction_type", ""),
                        "transaction_date": t.get("transaction_date") or t.get("filing_date") or "",
                        "shares": abs(t.get("transaction_shares") or 0),
                        "price_per_share": t.get("transaction_price_per_share") or 0,
                        "total_value": abs(t.get("transaction_value") or 0),
                        "shares_owned_after": t.get("shares_owned_after_transaction") or 0,
                        "timestamp": time.time(),
                    }

                    if self.on_trade:
                        self.on_trade(alert)

                    # Check PEAD combo for buy alerts
                    if alert_type in ("INSIDER_BUY", "LARGE_BUY"):
                        combo = _check_pead_combo(symbol, alert)
                        if combo and self.on_trade:
                            self.on_trade(combo)

                # Check for cluster buying
                if _detect_cluster(trades):
                    # Only alert once per cluster window
                    last_cluster = self._cache.get(symbol, {}).get("last_cluster_alert", 0)
                    if time.time() - last_cluster > CLUSTER_WINDOW_DAYS * 86400:
                        cluster_alert = {
                            "source_type": "insider_trade",
                            "symbol": symbol,
                            "alert_type": "CLUSTER_BUY",
                            "insider_name": "Multiple Insiders",
                            "insider_title": f"{CLUSTER_MIN_INSIDERS}+ insiders buying within {CLUSTER_WINDOW_DAYS} days",
                            "transaction_type": "CLUSTER",
                            "transaction_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                            "shares": 0,
                            "price_per_share": 0,
                            "total_value": 0,
                            "shares_owned_after": 0,
                            "timestamp": time.time(),
                        }
                        if self.on_trade:
                            self.on_trade(cluster_alert)

                        if symbol not in self._cache:
                            self._cache[symbol] = {}
                        self._cache[symbol]["last_cluster_alert"] = time.time()

                # Update cache
                if symbol not in self._cache:
                    self._cache[symbol] = {}
                self._cache[symbol]["seen_ids"] = list(cached_ids)[-200:]  # keep last 200 IDs
                self._cache[symbol]["last_checked"] = time.time()
                _save_cache(self._cache)

            except Exception as e:
                log.debug("Insider trade error for %s: %s", symbol, e)

            # Rate limit: be polite to the API
            await asyncio.sleep(0.5)

    async def _check_all_symbols_edgar(self):
        """Fallback: fetch insider trades from SEC EDGAR (free, via edgartools)."""
        try:
            import os as _os
            _os.environ.setdefault('EDGAR_IDENTITY', 'Raven raven@raven.trade')
            from edgar import Company
        except ImportError:
            log.warning("edgartools not installed. Run: pip install edgartools")
            return

        for symbol in self.symbols:
            try:
                c = Company(symbol)
                filings = c.get_filings(form='4')
                if not filings or len(filings) == 0:
                    continue

                cached_ids = set(self._cache.get(symbol, {}).get("seen_ids", []))

                for i in range(min(3, len(filings))):
                    f = filings[i]
                    if f.accession_no in cached_ids:
                        continue
                    try:
                        form4 = f.obj()
                        df = form4.to_dataframe()
                        for _, row in df.iterrows():
                            code = str(row.get('Code', ''))
                            if code != 'P':
                                continue
                            shares = float(row.get('Shares', 0) or 0)
                            price = float(row.get('Price', 0) or 0)
                            value = float(row.get('Value', 0) or 0)
                            if value == 0 and shares > 0 and price > 0:
                                value = shares * price
                            if value < 1000:
                                continue

                            alert_type = "LARGE_BUY" if value >= LARGE_BUY_THRESHOLD else "INSIDER_BUY"
                            alert = {
                                "source_type": "insider_trade",
                                "symbol": symbol,
                                "alert_type": alert_type,
                                "insider_name": str(row.get('Insider', form4.insider_name or 'Unknown')),
                                "insider_title": str(row.get('Position', '')),
                                "transaction_date": str(row.get('Date', f.filing_date))[:10],
                                "shares": int(shares),
                                "price_per_share": round(price, 2),
                                "total_value": round(value, 2),
                                "shares_owned_after": int(row.get('Remaining Shares', 0) or 0),
                                "timestamp": time.time(),
                            }
                            if self.on_trade:
                                self.on_trade(alert)

                            # Check PEAD combo
                            combo = _check_pead_combo(symbol, alert)
                            if combo and self.on_trade:
                                self.on_trade(combo)

                    except Exception:
                        continue

                    cached_ids.add(f.accession_no)

                if symbol not in self._cache:
                    self._cache[symbol] = {}
                self._cache[symbol]["seen_ids"] = list(cached_ids)[-200:]
                self._cache[symbol]["last_checked"] = time.time()
                _save_cache(self._cache)

            except Exception as e:
                log.debug("EDGAR insider error for %s: %s", symbol, e)

            await asyncio.sleep(1)  # SEC rate limit
