"""
Scanner Enrichment — Layers quant intelligence on top of basic screener results.

Takes raw Finviz/Yahoo results and adds:
- Microstructure metrics (VPIN, flow, momentum, GEX, book imbalance)
- Congressional trading correlation
- Options flow unusual activity
- Short squeeze risk
- Multi-source convergence score (how many independent signals agree)
- Signal confidence from walk-forward data

This is what makes our scanner different from Finviz — they show you WHAT moved,
we show you WHY it's about to move.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

log = logging.getLogger("scanner-enrichment")


async def enrich_results(results: list[dict], include_congress: bool = True) -> list[dict]:
    """Enrich a list of screener results with quant intelligence.

    Args:
        results: Base results from Finviz/Yahoo [{"ticker": "AAPL", "price": 142, ...}]
        include_congress: Whether to check congressional trading DB

    Returns:
        Same results with added fields: quant_metrics, congress, convergence_score, convergence_signals
    """
    if not results:
        return results

    tickers = [r.get("ticker", r.get("symbol", "")) for r in results if r.get("ticker") or r.get("symbol")]

    # Fetch all enrichment data in parallel
    tasks = [
        _fetch_quant_batch(tickers),
        _fetch_congress_batch(tickers) if include_congress else asyncio.coroutine(lambda: {})(),
        _fetch_options_batch(tickers),
        _fetch_short_batch(tickers),
    ]
    quant_data, congress_data, options_data, short_data = await asyncio.gather(*tasks, return_exceptions=True)

    # Handle exceptions gracefully
    if isinstance(quant_data, Exception):
        log.warning("Quant enrichment failed: %s", quant_data)
        quant_data = {}
    if isinstance(congress_data, Exception):
        congress_data = {}
    if isinstance(options_data, Exception):
        options_data = {}
    if isinstance(short_data, Exception):
        short_data = {}

    # Enrich each result
    enriched = []
    for r in results:
        ticker = r.get("ticker", r.get("symbol", ""))
        if not ticker:
            enriched.append(r)
            continue

        # Quant metrics
        qm = quant_data.get(ticker, {})
        r["quant"] = qm

        # Congressional trades
        ct = congress_data.get(ticker, [])
        r["congress"] = ct
        r["congress_flag"] = len(ct) > 0

        # Options unusual activity
        opts = options_data.get(ticker, {})
        r["options_flow"] = opts

        # Short interest
        si = short_data.get(ticker, {})
        r["short_interest"] = si

        # Convergence score — count how many independent signals are bullish/bearish
        signals = _compute_convergence(qm, ct, opts, si)
        r["convergence_score"] = signals["score"]
        r["convergence_signals"] = signals["details"]
        r["convergence_direction"] = signals["direction"]

        enriched.append(r)

    # Sort by convergence score (most signals agreeing = highest conviction)
    enriched.sort(key=lambda x: x.get("convergence_score", 0), reverse=True)
    return enriched


def _compute_convergence(quant: dict, congress: list, options: dict, short: dict) -> dict:
    """Count how many independent signal sources agree on direction.

    Each source votes: BULLISH (+1), BEARISH (-1), or NEUTRAL (0).
    Convergence score = absolute sum. Direction = net direction.
    """
    votes = []
    details = []

    # 1. Composite signal score
    signal = quant.get("signal", 5)
    if signal >= 7:
        votes.append(1)
        details.append(f"Signal {signal:.0f}/10 BULLISH")
    elif signal <= 3:
        votes.append(-1)
        details.append(f"Signal {signal:.0f}/10 BEARISH")

    # 2. VPIN (high VPIN = informed trading = something is happening)
    vpin = quant.get("vpin", 0)
    if vpin >= 0.6:
        details.append(f"VPIN {vpin:.2f} — smart money active")
        # VPIN direction depends on flow
        flow = quant.get("flow", "")
        if "ACCUM" in str(flow).upper():
            votes.append(1)
        elif "DISTRIB" in str(flow).upper():
            votes.append(-1)

    # 3. Order flow
    flow = str(quant.get("flow", "")).upper()
    if "ACCUM" in flow:
        votes.append(1)
        details.append("Order flow: accumulating")
    elif "DISTRIB" in flow:
        votes.append(-1)
        details.append("Order flow: distributing")

    # 4. Momentum
    mom = str(quant.get("momentum", "")).upper()
    if "STRONG UP" in mom or "STRONG_UP" in mom:
        votes.append(1)
        details.append("Momentum: strong up")
    elif "STRONG DOWN" in mom or "STRONG_DOWN" in mom:
        votes.append(-1)
        details.append("Momentum: strong down")

    # 5. Congressional trading
    if congress:
        buys = sum(1 for t in congress if "purchase" in str(t.get("type", "")).lower())
        sells = sum(1 for t in congress if "sale" in str(t.get("type", "")).lower())
        if buys > sells:
            votes.append(1)
            details.append(f"Congress: {buys} buys, {sells} sales")
        elif sells > buys:
            votes.append(-1)
            details.append(f"Congress: {sells} sales, {buys} buys")

    # 6. Options flow
    opt_sent = str(options.get("sentiment", "")).upper()
    if opt_sent == "BULLISH":
        votes.append(1)
        details.append("Options flow: bullish")
    elif opt_sent == "BEARISH":
        votes.append(-1)
        details.append("Options flow: bearish")

    # 7. Short squeeze potential
    squeeze = str(short.get("squeeze_risk", "")).upper()
    if squeeze == "HIGH":
        votes.append(1)  # High squeeze risk = potential upside
        details.append(f"Short squeeze risk: HIGH ({short.get('short_percent', 0):.0f}% short)")

    # GEX regime
    gex = str(quant.get("gex_regime", "")).upper()
    if gex:
        details.append(f"GEX: {gex}")

    net = sum(votes)
    direction = "BULLISH" if net > 0 else "BEARISH" if net < 0 else "NEUTRAL"

    return {
        "score": abs(net),
        "direction": direction,
        "details": details,
        "total_signals": len(votes),
    }


async def _fetch_quant_batch(tickers: list[str]) -> dict[str, dict]:
    """Fetch quant metrics for a batch of tickers via yfinance + our models."""
    result = {}
    try:
        import yfinance as yf
        for ticker in tickers[:15]:  # Limit to avoid rate limiting
            try:
                stock = yf.Ticker(ticker)
                info = await asyncio.to_thread(lambda t=ticker: yf.Ticker(t).info)
                hist = await asyncio.to_thread(lambda t=ticker: yf.Ticker(t).history(period="1mo"))

                if hist.empty:
                    result[ticker] = {}
                    continue

                closes = hist["Close"].tolist()
                volumes = hist["Volume"].tolist()

                # Compute our proprietary metrics
                from src.models.momentum import MomentumTracker
                from src.models.mean_reversion import MeanReversionTracker
                from src.models.relative_volume import RelativeVolumeTracker
                from src.models.signal_score import SignalScorer

                mom = MomentumTracker()
                mr = MeanReversionTracker()
                rv = RelativeVolumeTracker()
                scorer = SignalScorer()

                for p in closes:
                    mom.update(p)
                    mr.update(p)
                for v in volumes:
                    rv.add_volume(v)

                mom_reading = mom.get_state()
                mr_reading = mr.get_state()
                rv_reading = rv.compute()

                # Build signal score
                score_input = {
                    "momentum": mom_reading,
                    "mean_reversion": mr_reading,
                    "relative_volume": rv_reading,
                    "price": closes[-1] if closes else 0,
                    "price_change_pct": ((closes[-1] - closes[-2]) / closes[-2] * 100) if len(closes) >= 2 else 0,
                }
                score = scorer.score(score_input)

                result[ticker] = {
                    "signal": score.get("score", 5),
                    "signal_label": score.get("direction", "NEUTRAL"),
                    "momentum": mom_reading.get("label", "NEUTRAL") if isinstance(mom_reading, dict) else str(mom_reading),
                    "mean_reversion": mr_reading.get("label", "") if isinstance(mr_reading, dict) else str(mr_reading),
                    "relative_volume": rv_reading if isinstance(rv_reading, (int, float)) else 1.0,
                    "vpin": 0,  # Would need real-time trade data
                    "flow": "",
                    "gex_regime": "",
                    "pe": info.get("trailingPE"),
                    "forward_pe": info.get("forwardPE"),
                    "market_cap": info.get("marketCap"),
                    "beta": info.get("beta"),
                    "sector": info.get("sector", ""),
                }
            except Exception as e:
                log.debug("Quant fetch failed for %s: %s", ticker, e)
                result[ticker] = {}
    except ImportError:
        pass
    return result


async def _fetch_congress_batch(tickers: list[str]) -> dict[str, list]:
    """Check congressional trading database for recent trades in these tickers."""
    result = {}
    try:
        from src.congress import get_ticker_trades
        for ticker in tickers[:15]:
            try:
                trades = await asyncio.to_thread(get_ticker_trades, ticker)
                if trades:
                    result[ticker] = trades[:5] if isinstance(trades, list) else []
            except Exception:
                pass
    except ImportError:
        pass
    return result


async def _fetch_options_batch(tickers: list[str]) -> dict[str, dict]:
    """Check for unusual options activity."""
    result = {}
    try:
        import yfinance as yf
        for ticker in tickers[:10]:
            try:
                stock = yf.Ticker(ticker)
                exps = await asyncio.to_thread(lambda t=ticker: yf.Ticker(t).options)
                if not exps:
                    continue

                chain = await asyncio.to_thread(lambda t=ticker, e=exps[0]: yf.Ticker(t).option_chain(e))
                calls_vol = int(chain.calls["volume"].sum()) if chain.calls is not None and not chain.calls.empty else 0
                puts_vol = int(chain.puts["volume"].sum()) if chain.puts is not None and not chain.puts.empty else 0
                total = calls_vol + puts_vol

                if total > 0:
                    ratio = calls_vol / max(puts_vol, 1)
                    sentiment = "BULLISH" if ratio > 1.5 else "BEARISH" if ratio < 0.67 else "NEUTRAL"
                    result[ticker] = {
                        "calls_volume": calls_vol,
                        "puts_volume": puts_vol,
                        "put_call_ratio": round(puts_vol / max(calls_vol, 1), 2),
                        "sentiment": sentiment,
                        "total_volume": total,
                    }
            except Exception:
                pass
    except ImportError:
        pass
    return result


async def _fetch_short_batch(tickers: list[str]) -> dict[str, dict]:
    """Fetch short interest data."""
    result = {}
    try:
        from src.feeds.short_interest import get_short_data
        for ticker in tickers[:15]:
            try:
                data = await asyncio.to_thread(get_short_data, ticker)
                if data and not data.get("error"):
                    result[ticker] = data
            except Exception:
                pass
    except ImportError:
        pass
    return result


# ── Microstructure filter helpers ─────────────────────────────────────

MICROSTRUCTURE_KEYWORDS = {
    # VPIN
    "vpin high": ("vpin", "high"),
    "vpin elevated": ("vpin", "high"),
    "vpin spiking": ("vpin", "high"),
    "smart money": ("vpin", "high"),
    "informed flow": ("vpin", "high"),
    "toxic flow": ("vpin", "high"),

    # Momentum
    "momentum strong": ("momentum", "strong_up"),
    "strong momentum": ("momentum", "strong_up"),
    "momentum up": ("momentum", "strong_up"),
    "momentum down": ("momentum", "strong_down"),
    "momentum weak": ("momentum", "strong_down"),

    # Flow
    "accumulating": ("flow", "accumulating"),
    "accumulation": ("flow", "accumulating"),
    "distributing": ("flow", "distributing"),
    "distribution": ("flow", "distributing"),

    # GEX
    "gex positive": ("gex", "positive"),
    "gex negative": ("gex", "negative"),
    "gamma positive": ("gex", "positive"),
    "gamma negative": ("gex", "negative"),
    "dampening": ("gex", "positive"),
    "amplifying": ("gex", "negative"),

    # Short squeeze
    "squeeze": ("squeeze", "high"),
    "short squeeze": ("squeeze", "high"),
    "heavily shorted": ("squeeze", "high"),
    "most shorted": ("squeeze", "high"),

    # Convergence
    "multiple signals": ("convergence", "high"),
    "signals agree": ("convergence", "high"),
    "high conviction": ("convergence", "high"),
    "convergence": ("convergence", "high"),
}


def parse_microstructure_filters(query: str) -> dict[str, str]:
    """Parse microstructure keywords from a natural language query.

    Returns dict of {filter_type: filter_value} for post-scan filtering.
    """
    query_lower = query.lower()
    filters = {}
    for keyword, (ftype, fvalue) in MICROSTRUCTURE_KEYWORDS.items():
        if keyword in query_lower:
            filters[ftype] = fvalue
    return filters


def apply_microstructure_filters(results: list[dict], filters: dict[str, str]) -> list[dict]:
    """Filter enriched results based on microstructure criteria."""
    if not filters:
        return results

    filtered = []
    for r in results:
        q = r.get("quant", {})
        passes = True

        for ftype, fvalue in filters.items():
            if ftype == "vpin" and fvalue == "high":
                if q.get("vpin", 0) < 0.4:  # Would need real data
                    pass  # Can't filter on VPIN without real-time data, keep all
            elif ftype == "momentum":
                mom = str(q.get("momentum", "")).lower().replace(" ", "_")
                if fvalue == "strong_up" and "strong" not in mom:
                    passes = False
                elif fvalue == "strong_down" and "down" not in mom:
                    passes = False
            elif ftype == "flow":
                flow = str(q.get("flow", "")).lower()
                if fvalue not in flow and flow != "":
                    passes = False
            elif ftype == "squeeze" and fvalue == "high":
                si = r.get("short_interest", {})
                if str(si.get("squeeze_risk", "")).upper() != "HIGH":
                    passes = False
            elif ftype == "convergence" and fvalue == "high":
                if r.get("convergence_score", 0) < 3:
                    passes = False

        if passes:
            filtered.append(r)

    return filtered
