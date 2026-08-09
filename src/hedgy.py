"""
Hedgy — Autonomous AI analyst that lives inside Raven.

Runs on a schedule (every 15 min during market hours), reads the user's
watchlists and portfolio positions, gathers per-ticker signals, and
synthesizes a grounded market brief where every recommendation cites
specific evidence from the data.

The output is structured as a series of "messages" that render as a
one-way chat feed in the /hedgy tab. Hedgy talks, the user reads.

Grounding model (adapted from deep-thinking):
  VERIFIED   — directly observed in current data (VPIN=0.38, VIX=14.8)
  PROBABLE   — inferred from multiple confirming signals (GEX positive + low VPIN = mean-revert regime)
  INFERRED   — single-signal or historical pattern (P/C < 0.85 historically precedes pullbacks)
  SPECULATIVE — LLM reasoning without direct data support (kept to minimum)

Every claim in every message carries an `evidence` list so the UI can
show exactly why Hedgy said what it said.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

logger = logging.getLogger("raven.hedgy")

ET = ZoneInfo("America/New_York")
DATA_DIR = Path("data/hedgy")
LATEST_FILE = DATA_DIR / "latest.json"
HISTORY_DIR = DATA_DIR / "history"

# Fallback watchlist if user has none configured
DEFAULT_WATCHLIST = ["SPY", "QQQ", "AAPL", "NVDA", "TSLA", "MSFT", "AMZN", "GOOGL", "META"]


# ─── Data Gathering ────────────────────────────────────────

def _gather_user_watchlists(user_id: int = 0) -> dict[str, list[str]]:
    """Load the user's watchlists. Returns {"name": [symbols]}."""
    try:
        wl_dir = Path("data/watchlists")
        wl_file = wl_dir / f"{user_id}.json"
        if wl_file.exists():
            return json.loads(wl_file.read_text())
        # Try default watchlists
        default = wl_dir / "default.json"
        if default.exists():
            return json.loads(default.read_text())
    except Exception:
        pass
    return {"Default": DEFAULT_WATCHLIST}


def _gather_all_watchlist_symbols(user_id: int = 0) -> list[str]:
    """Flatten all user watchlists into a unique symbol list."""
    watchlists = _gather_user_watchlists(user_id)
    symbols = set()
    for syms in watchlists.values():
        symbols.update(s.upper() for s in syms)
    return sorted(symbols) if symbols else DEFAULT_WATCHLIST


def _gather_portfolio(user_id: int = 0) -> dict | None:
    """Get paper trading portfolio."""
    try:
        from src.paper_trading import PaperTrader
        trader = PaperTrader(user_id)
        return trader.get_portfolio()
    except Exception:
        return None


def _gather_portfolio_risk(user_id: int = 0) -> dict | None:
    """Get portfolio risk breakdown."""
    try:
        from src.portfolio.risk_manager import RiskManager
        from src.paper_trading import PaperTrader
        trader = PaperTrader(user_id)
        portfolio = trader.get_portfolio()
        rm = RiskManager()
        return {
            "sectors": rm.get_sector_breakdown(portfolio),
            "drawdown_pct": round((portfolio.get("equity", 0) / max(portfolio.get("initial_balance", 1), 1) - 1) * 100, 2),
        }
    except Exception:
        return None


def _gather_engine_state() -> dict | None:
    """Read confidence + signals from the running engine."""
    try:
        import server
        if not server.engine or not server.engine.state:
            return None
        s = server.engine.state
        metrics = server._build_confidence_metrics(s)
        from src.models.confidence import compute_confidence
        result = compute_confidence(metrics)
        vix_data = server._get_vix_data()
        result["vix_current"] = vix_data.get("vix_current", 0)
        result["vix_regime"] = vix_data.get("vix_regime", "")
        result["vix_percentile"] = vix_data.get("vix_percentile", 0)
        result["signals"] = metrics
        return result
    except Exception as e:
        logger.debug("Engine state unavailable: %s", e)
        return None


def _gather_sectors() -> dict | None:
    """Sector ETF performance. 10-second timeout to avoid blocking."""
    import concurrent.futures

    def _fetch():
        import yfinance as yf
        etfs = {"XLK": "Tech", "XLF": "Financials", "XLE": "Energy", "XLV": "Healthcare",
                "XLI": "Industrials", "XLP": "Staples", "XLY": "Discretionary",
                "XLU": "Utilities", "XLRE": "Real Estate"}
        tickers = yf.Tickers(" ".join(etfs.keys()))
        result = {}
        for sym, name in etfs.items():
            try:
                info = tickers.tickers[sym].fast_info
                chg = info.get("regularMarketDayChangePercent", 0)
                result[name] = {
                    "symbol": sym,
                    "price": round(float(info.get("lastPrice", 0)), 2),
                    "change_pct": round(float(chg) * 100 if chg else 0, 2),
                }
            except Exception:
                continue
        return result or None

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_fetch)
            return future.result(timeout=10)
    except (concurrent.futures.TimeoutError, Exception) as e:
        logger.debug("Sector fetch timed out or failed: %s", e)
        return None


def _gather_calibrations(symbols: list[str]) -> dict:
    """Calibration quality for symbols."""
    cal_dir = Path("data/calibration")
    if not cal_dir.exists():
        return {}
    results = {}
    for sym in symbols:
        cal_file = cal_dir / f"{sym}.json"
        if cal_file.exists():
            try:
                data = json.loads(cal_file.read_text())
                results[sym] = {
                    "ic": data.get("composite_ic", 0),
                    "horizon": data.get("best_horizon", 0),
                    "calibrated_at": data.get("calibrated_at", ""),
                }
            except Exception:
                continue
    return results


def _gather_recent_alerts() -> list[dict]:
    """Recent signal alerts."""
    try:
        from src.alerts.hit_tracker import get_recent_alerts
        return get_recent_alerts(hours=4)
    except Exception:
        return []


# ─── Evidence Grounding ────────────────────────────────────

def _ground_claim(level: str, signal: str, value: str, interpretation: str) -> dict:
    """Create an evidence citation for a claim.

    level: VERIFIED | PROBABLE | INFERRED | SPECULATIVE
    signal: name of the data source (e.g., "VPIN", "GEX", "VIX")
    value: the raw value observed (e.g., "0.38", "positive", "14.8")
    interpretation: what this means (e.g., "minimal toxic flow")
    """
    return {"level": level, "signal": signal, "value": str(value), "interpretation": interpretation}


def _build_grounded_signals(engine_data: dict) -> list[dict]:
    """Build evidence-grounded signal readings from engine state."""
    if not engine_data:
        return []

    sigs = engine_data.get("signals", {})
    evidence = []

    vpin = sigs.get("vpin", 0)
    if vpin > 0:
        if vpin > 0.7:
            evidence.append(_ground_claim("VERIFIED", "VPIN", f"{vpin:.3f}", "high toxic flow, informed traders active"))
        elif vpin > 0.5:
            evidence.append(_ground_claim("VERIFIED", "VPIN", f"{vpin:.3f}", "moderate informed flow, market makers widening spreads"))
        else:
            evidence.append(_ground_claim("VERIFIED", "VPIN", f"{vpin:.3f}", "low toxic flow, market makers comfortable"))

    gex = sigs.get("gex", "")
    if gex:
        if gex == "positive":
            evidence.append(_ground_claim("VERIFIED", "GEX", "positive", "dealers long gamma, will dampen volatility"))
        elif gex == "negative":
            evidence.append(_ground_claim("VERIFIED", "GEX", "negative", "dealers short gamma, will amplify moves"))

    vix = engine_data.get("vix_current", 0)
    if vix > 0:
        regime = "elevated, risk-off" if vix > 25 else "normal" if vix > 15 else "subdued, low vol"
        evidence.append(_ground_claim("VERIFIED", "VIX", f"{vix:.1f}", regime))

    ofi = sigs.get("order_flow", 0)
    if abs(ofi) > 0.01:
        direction = "buy pressure" if ofi > 0 else "sell pressure"
        evidence.append(_ground_claim("VERIFIED", "Order Flow", f"{ofi:+.3f}", direction))

    bi = sigs.get("book_imbalance", 0)
    if bi > 0:
        side = "bid-heavy (buyers)" if bi > 0.55 else "ask-heavy (sellers)" if bi < 0.45 else "balanced"
        evidence.append(_ground_claim("VERIFIED", "Book Imbalance", f"{bi:.2f}", side))

    hawkes = sigs.get("hawkes_branching", 0)
    if hawkes > 0:
        clustering = "high clustering, self-exciting" if hawkes > 0.5 else "moderate clustering" if hawkes > 0.3 else "low clustering, exogenous"
        evidence.append(_ground_claim("VERIFIED", "Hawkes", f"{hawkes:.3f}", clustering))

    mom = sigs.get("momentum", 0)
    if abs(mom) > 0.0001:
        trend = "positive momentum" if mom > 0 else "negative momentum"
        evidence.append(_ground_claim("VERIFIED", "Momentum", f"{mom:.4f}", trend))

    z = sigs.get("mean_reversion", 0)
    if abs(z) > 0.5:
        zone = "overbought" if z > 2 else "extended up" if z > 1 else "oversold" if z < -2 else "extended down" if z < -1 else "mild deviation"
        evidence.append(_ground_claim("VERIFIED", "Z-Score", f"{z:.2f}", zone))

    rv = sigs.get("relative_volume", 0)
    if rv > 0:
        vol_desc = "high conviction volume" if rv > 2 else "above average" if rv > 1.3 else "average" if rv > 0.8 else "low volume, weak conviction"
        evidence.append(_ground_claim("VERIFIED", "Rel Volume", f"{rv:.2f}x", vol_desc))

    iv_pct = sigs.get("iv_percentile", 0)
    if iv_pct > 0:
        iv_desc = "options expensive" if iv_pct > 70 else "options cheap" if iv_pct < 30 else "fair IV"
        evidence.append(_ground_claim("VERIFIED", "IV Percentile", f"{iv_pct:.0f}%", iv_desc))

    pc = sigs.get("put_call_ratio", 0)
    if pc > 0:
        pc_desc = "bearish sentiment (contrarian bullish)" if pc > 1.2 else "bullish complacency (contrarian bearish)" if pc < 0.7 else "neutral"
        evidence.append(_ground_claim("VERIFIED", "Put/Call", f"{pc:.2f}", pc_desc))

    kyle = sigs.get("kyle_lambda", 0)
    if kyle > 0:
        depth = "thin book, high impact" if kyle > 0.005 else "deep book, low impact" if kyle < 0.001 else "moderate depth"
        evidence.append(_ground_claim("VERIFIED", "Kyle Lambda", f"{kyle:.4f}", depth))

    if "vwap_distance" in sigs:
        vwap_dist = sigs["vwap_distance"]
        vwap_desc = "above VWAP, bullish" if vwap_dist > 0.5 else "below VWAP, bearish" if vwap_dist < -0.5 else "near VWAP"
        evidence.append(_ground_claim("VERIFIED", "VWAP Distance", f"{vwap_dist:+.2f}", vwap_desc))

    if "rv_iv_spread" in sigs:
        rv_iv = sigs["rv_iv_spread"]
        rv_iv_desc = "realized vol exceeds implied, underpriced options" if rv_iv > 2 else "implied exceeds realized, overpriced options" if rv_iv < -2 else "RV/IV balanced"
        evidence.append(_ground_claim("VERIFIED", "RV-IV Spread", f"{rv_iv:+.1f}", rv_iv_desc))

    return evidence


# ─── Chat Message Builder ──────────────────────────────────

def _msg(role: str, content: str, evidence: list[dict] | None = None, meta: dict | None = None) -> dict:
    """Build a single chat message for the feed."""
    m = {"role": role, "content": content, "ts": datetime.now(ET).isoformat()}
    if evidence:
        m["evidence"] = evidence
    if meta:
        m["meta"] = meta
    return m


# ─── LLM Synthesis ─────────────────────────────────────────

SYSTEM_PROMPT = """You are Hedgy, the in-house analyst at Raven. You read 14 quant signals and the user's portfolio, then write a market brief.

VOICE: Terse. Specific. No filler. A PM's sticky note, not a chatbot.
- "VPIN 0.38, clean" not "VPIN is currently at a relatively low level of 0.38"
- Name the number. Name the threshold. Name the trade.
- No "it's worth noting," no "let's dive in," no "here's the thing." State the point.
- No em dashes. Use periods.
- Two sentences beat four when the signal is clear.

AUDIENCE: Both experienced quants and first-time traders read this.
- When you first mention a signal, add a plain-English parenthetical: "VPIN 0.38 (measures smart-money activity, low = safe)"
- After the first mention, use the acronym alone.
- Actions should say what to do AND why in one sentence.
- Never assume the reader knows what GEX, Hawkes, or Kyle lambda means.

GROUNDING: Every claim needs a tag.
- VERIFIED: read directly from data (VPIN=0.38, VIX=14.8)
- PROBABLE: two or more signals agree (GEX positive + VPIN low = mean-revert regime)
- INFERRED: one signal or a historical pattern
- SPECULATIVE: forward guess without data. Minimize these. Flag them.
- Never invent a number. If you don't have the data, say so.

OUTPUT: Valid JSON. No markdown wrapping.
{
  "messages": [
    {
      "type": "market_overview",
      "content": "2-3 sentences. Cite signal values.",
      "evidence": [{"level": "VERIFIED", "signal": "VIX", "value": "14.8", "interpretation": "low vol"}]
    },
    {
      "type": "portfolio_review",
      "content": "Holdings, concentration, what's working, what isn't.",
      "evidence": [...]
    },
    {
      "type": "ticker_analysis",
      "symbol": "NVDA",
      "action": "WATCH_FOR_ENTRY|BUY|SELL|HOLD|TRIM|AVOID",
      "content": "Why. One paragraph max.",
      "evidence": [...]
    },
    {
      "type": "risk_alert",
      "severity": "LOW|MODERATE|HIGH|CRITICAL",
      "content": "What, when, trigger level.",
      "evidence": [...]
    },
    {
      "type": "action_plan",
      "content": "What I'd do with this portfolio right now.",
      "actions": ["action with price or threshold", "..."],
      "evidence": [...]
    }
  ]
}

STRUCTURE:
- 4-8 messages. Start with market_overview, end with action_plan.
- One ticker_analysis per symbol that has a trade. Skip the rest.
- portfolio_review only if the user holds something.
- Every message gets at least one evidence citation."""


def _synthesize_llm(context: str) -> list[dict] | None:
    """LLM synthesis. Returns list of chat messages or None."""
    try:
        from src.agents.llm_client import get_llm_client
        client = get_llm_client()
    except Exception:
        return None

    try:
        response = client.chat(SYSTEM_PROMPT, f"Current state:\n\n{context}", temperature=0.3, max_tokens=4096)
        if not response or response.startswith("[ERROR"):
            return None
        text = response.strip()
        # Strip markdown code fences
        if "```json" in text:
            text = text.split("```json", 1)[1]
        if "```" in text:
            if text.startswith("```"):
                text = text.split("\n", 1)[1] if "\n" in text else text
            text = text.split("```")[0]
        text = text.strip()
        # Find the JSON object boundaries
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            text = text[start:end]
        data = json.loads(text)
        return data.get("messages", [])
    except json.JSONDecodeError as e:
        logger.warning("Hedgy LLM returned non-JSON: %s (first 200 chars: %s)", e, response[:200] if response else "")
    except Exception as e:
        logger.warning("Hedgy LLM failed: %s", e)
    return None


# ─── Heuristic Fallback ───────────────────────────────────

def _heuristic_messages(
    engine_data: dict | None,
    evidence: list[dict],
    portfolio: dict | None,
    sectors: dict | None,
    watchlist_symbols: list[str],
    market_phase: str,
    calibrations: dict | None = None,
) -> list[dict]:
    """Build chat messages without LLM, using raw signals and rules."""
    messages = []
    calibrations = calibrations or {}

    # Market overview
    if engine_data:
        score = engine_data.get("score", 0)
        direction = engine_data.get("direction", "NEUTRAL")
        conviction = engine_data.get("conviction", "LOW")
        vix = engine_data.get("vix_current", 0)
        sigs = engine_data.get("signals", {})

        overview_parts = []
        overview_evidence = []

        # Check for low-volume invalidation before making directional claims
        rv = sigs.get("relative_volume", 0)
        low_volume = rv > 0 and rv < 0.5

        # Confidence + direction (invalidated by low volume)
        if low_volume:
            overview_parts.append(f"Score {score}/100 {direction}, but volume is {rv:.2f}x normal. "
                                  f"Too thin to trust. Wait for volume above 1.0x before acting.")
            overview_evidence.append(_ground_claim("VERIFIED", "Confidence", str(score), f"{direction.lower()}, unconfirmed"))
            overview_evidence.append(_ground_claim("VERIFIED", "Rel Volume", f"{rv:.2f}x", "below 0.5x, signals unreliable"))
        elif score >= 70:
            overview_parts.append(f"Score {score}/100, {direction} ({conviction}). "
                                  f"{'Buyers in control.' if direction == 'LONG' else 'Sellers in control.'}")
            overview_evidence.append(_ground_claim("VERIFIED", "Confidence", str(score), f"strong {direction.lower()}"))
        elif score >= 50:
            overview_parts.append(f"Score {score}/100, leaning {direction}. Not strong enough to act on alone.")
            overview_evidence.append(_ground_claim("VERIFIED", "Confidence", str(score), f"moderate {direction.lower()}"))
        else:
            overview_parts.append(f"Score {score}/100. No edge. Flat market or conflicting signals.")
            overview_evidence.append(_ground_claim("VERIFIED", "Confidence", str(score), "no directional edge"))

        # VIX
        if vix > 0:
            regime = "elevated" if vix > 25 else "subdued" if vix < 15 else "normal"
            overview_parts.append(f"VIX at {vix:.1f} ({regime}).")
            overview_evidence.append(_ground_claim("VERIFIED", "VIX", f"{vix:.1f}", regime))

        # VPIN (measures how much "smart money" is trading. Higher = more informed flow, riskier for retail.)
        vpin = sigs.get("vpin", 0)
        if vpin > 0:
            if vpin > 0.7:
                overview_parts.append(f"VPIN {vpin:.2f}, above 0.70 danger zone. Smart money is active. Retail should step aside.")
                overview_evidence.append(_ground_claim("VERIFIED", "VPIN", f"{vpin:.2f}", "toxic flow, circuit breaker level"))
            elif vpin > 0.55:
                overview_parts.append(f"VPIN {vpin:.2f}, approaching 0.55 caution line. Informed flow picking up.")
                overview_evidence.append(_ground_claim("VERIFIED", "VPIN", f"{vpin:.2f}", "elevated, caution zone"))
            elif vpin > 0.40:
                overview_parts.append(f"VPIN {vpin:.2f}, normal. No unusual informed activity.")
                overview_evidence.append(_ground_claim("VERIFIED", "VPIN", f"{vpin:.2f}", "normal range"))
            else:
                overview_parts.append(f"VPIN {vpin:.2f}, clean. Market makers are comfortable quoting tight spreads.")
                overview_evidence.append(_ground_claim("VERIFIED", "VPIN", f"{vpin:.2f}", "clean, below 0.40"))

        # GEX (tells you whether options dealers will calm the market down or make it worse)
        gex = sigs.get("gex", "")
        if gex:
            if gex == "positive":
                overview_parts.append("GEX positive. Options dealers will dampen big moves (good for dip-buying).")
                overview_evidence.append(_ground_claim("VERIFIED", "GEX", "positive", "dealers dampen volatility"))
                if vpin < 0.5:
                    overview_parts.append("Low VPIN + positive GEX = mean-reversion environment. Dips get bought, rips get sold.")
                    overview_evidence.append(_ground_claim("PROBABLE", "GEX+VPIN", f"positive/{vpin:.2f}", "mean-reversion regime"))
            elif gex == "negative":
                overview_parts.append("GEX negative. Options dealers will amplify moves in both directions. Higher risk.")
                overview_evidence.append(_ground_claim("VERIFIED", "GEX", "negative", "dealers amplify volatility"))
                if vpin > 0.5:
                    overview_parts.append("Negative GEX + elevated VPIN = worst combo. Moves will overshoot and informed money is active.")
                    overview_evidence.append(_ground_claim("PROBABLE", "GEX+VPIN", f"negative/{vpin:.2f}", "trend regime, amplified"))

        # Hawkes (measures whether trades are triggering more trades. High = momentum cascading.)
        hawkes = sigs.get("hawkes_branching", 0)
        if hawkes > 0.5:
            overview_parts.append(f"Hawkes {hawkes:.2f}. Trades are triggering more trades. Momentum is cascading, not organic.")
            overview_evidence.append(_ground_claim("VERIFIED", "Hawkes", f"{hawkes:.3f}", "self-exciting, cascading"))
        elif hawkes > 0.35:
            overview_parts.append(f"Hawkes {hawkes:.2f}. Moderate clustering in order flow.")
            overview_evidence.append(_ground_claim("VERIFIED", "Hawkes", f"{hawkes:.3f}", "moderate clustering"))
        elif hawkes > 0:
            overview_parts.append(f"Hawkes {hawkes:.2f}. Low clustering, organic order flow.")
            overview_evidence.append(_ground_claim("VERIFIED", "Hawkes", f"{hawkes:.3f}", "low clustering, exogenous"))

        # Momentum (are prices trending up or down over multiple timeframes?)
        momentum = sigs.get("momentum", 0)
        z_score_ov = sigs.get("mean_reversion", 0)
        if abs(momentum) > 0.001:
            trend = "up" if momentum > 0 else "down"
            overview_parts.append(f"Momentum {momentum:.4f}, trending {trend}.")
            overview_evidence.append(_ground_claim("VERIFIED", "Momentum", f"{momentum:.4f}", f"{trend}trend"))
        else:
            overview_parts.append(f"Momentum {momentum:.4f}, flat. No trend.")
            overview_evidence.append(_ground_claim("VERIFIED", "Momentum", f"{momentum:.4f}", "flat"))
        if abs(z_score_ov) > 1.0:
            zone = "overbought, due for pullback" if z_score_ov > 2 else "stretched up" if z_score_ov > 1 else "oversold, bounce candidate" if z_score_ov < -2 else "stretched down"
            overview_parts.append(f"Z-score {z_score_ov:.2f} ({zone}).")
            overview_evidence.append(_ground_claim("VERIFIED", "Z-Score", f"{z_score_ov:.2f}", zone))
        else:
            overview_parts.append(f"Z-score {z_score_ov:.2f}, neutral zone. No mean reversion signal.")
            overview_evidence.append(_ground_claim("VERIFIED", "Z-Score", f"{z_score_ov:.2f}", "neutral"))

        # Book imbalance (who's bigger on the order book, buyers or sellers?)
        bi = sigs.get("book_imbalance", 0)
        if bi > 0.58:
            overview_parts.append(f"Book imbalance {bi:.2f}. More buy orders than sell orders stacked up.")
            overview_evidence.append(_ground_claim("VERIFIED", "Book Imbalance", f"{bi:.2f}", "bid-heavy, buyers in control"))
        elif bi > 0 and bi < 0.42:
            overview_parts.append(f"Book imbalance {bi:.2f}. Sellers stacked heavier on the book.")
            overview_evidence.append(_ground_claim("VERIFIED", "Book Imbalance", f"{bi:.2f}", "ask-heavy, sellers pressing"))
        elif bi > 0:
            overview_parts.append(f"Book imbalance {bi:.2f}. Balanced, neither side dominant.")
            overview_evidence.append(_ground_claim("VERIFIED", "Book Imbalance", f"{bi:.2f}", "balanced"))

        # Order flow (net buying vs selling pressure)
        ofi = sigs.get("order_flow", 0)
        if abs(ofi) > 0.1:
            flow_dir = "net buying" if ofi > 0 else "net selling"
            overview_parts.append(f"Order flow {ofi:+.3f}, {flow_dir}.")
            overview_evidence.append(_ground_claim("VERIFIED", "Order Flow", f"{ofi:+.3f}", flow_dir))
        else:
            overview_parts.append(f"Order flow {ofi:+.3f}, quiet. No significant pressure either way.")
            overview_evidence.append(_ground_claim("VERIFIED", "Order Flow", f"{ofi:+.3f}", "neutral"))

        # Kyle's Lambda (how much does one trade move the price? High = thin, dangerous.)
        kyle = sigs.get("kyle_lambda", 0)
        if kyle > 0.003:
            overview_parts.append(f"Kyle lambda {kyle:.4f}. Book is thin. Single trades move the price.")
            overview_evidence.append(_ground_claim("VERIFIED", "Kyle Lambda", f"{kyle:.4f}", "thin liquidity"))
        elif kyle > 0:
            depth = "moderate depth" if kyle > 0.001 else "deep book, low price impact"
            overview_parts.append(f"Kyle lambda {kyle:.4f}. {depth.capitalize()}.")
            overview_evidence.append(_ground_claim("VERIFIED", "Kyle Lambda", f"{kyle:.4f}", depth))

        # Relative volume (is today busier than usual?)
        if not low_volume and rv > 1.5:
            overview_parts.append(f"Volume {rv:.1f}x normal. Moves have conviction.")
            overview_evidence.append(_ground_claim("VERIFIED", "Rel Volume", f"{rv:.1f}x", "above average"))
        elif not low_volume and rv > 0:
            vol_label = "average volume" if rv >= 0.8 else "below average volume"
            overview_parts.append(f"Relative volume {rv:.2f}x. {vol_label.capitalize()}.")
            overview_evidence.append(_ground_claim("VERIFIED", "Rel Volume", f"{rv:.2f}x", vol_label))

        # IV percentile (are options cheap or expensive relative to the past year?)
        iv_pct = sigs.get("iv_percentile", 0)
        if iv_pct > 70:
            overview_parts.append(f"IV {iv_pct:.0f}th percentile. Options expensive. Selling premium favored over buying.")
            overview_evidence.append(_ground_claim("VERIFIED", "IV Percentile", f"{iv_pct:.0f}%", "expensive"))
        elif iv_pct > 0 and iv_pct < 25:
            overview_parts.append(f"IV {iv_pct:.0f}th percentile. Options cheap. Good time to buy protection or calls.")
            overview_evidence.append(_ground_claim("VERIFIED", "IV Percentile", f"{iv_pct:.0f}%", "cheap"))
        elif iv_pct > 0:
            overview_parts.append(f"IV {iv_pct:.0f}th percentile. Fair value, no edge in options pricing.")
            overview_evidence.append(_ground_claim("VERIFIED", "IV Percentile", f"{iv_pct:.0f}%", "fair value"))

        # Put/Call (when everyone bets one way, the market often goes the other)
        pc = sigs.get("put_call_ratio", 0)
        if pc > 1.2:
            overview_parts.append(f"Put/call {pc:.2f}. Heavy put buying (everyone bearish). Historically contrarian bullish.")
            overview_evidence.append(_ground_claim("VERIFIED", "Put/Call", f"{pc:.2f}", "bearish crowd, contrarian bullish"))
        elif pc > 0 and pc < 0.7:
            overview_parts.append(f"Put/call {pc:.2f}. Low put buying (complacent). Historically contrarian bearish.")
            overview_evidence.append(_ground_claim("VERIFIED", "Put/Call", f"{pc:.2f}", "complacent, contrarian bearish"))
        elif pc > 0:
            overview_parts.append(f"Put/call {pc:.2f}. Neutral sentiment, no contrarian signal.")
            overview_evidence.append(_ground_claim("VERIFIED", "Put/Call", f"{pc:.2f}", "neutral"))

        # Dark pool (large off-exchange trades, usually institutional)
        dp = sigs.get("dark_pool", 0)
        if abs(dp) > 1:
            dp_dir = "buying" if dp > 0 else "selling"
            overview_parts.append(f"Dark pool: {abs(dp):.0f} large prints, institutional {dp_dir}.")
            overview_evidence.append(_ground_claim("VERIFIED", "Dark Pool", f"{dp:.0f} prints", f"institutional {dp_dir}"))

        # VWAP distance (price relative to volume-weighted average)
        if "vwap_distance" in sigs:
            vwap_dist = sigs["vwap_distance"]
            if vwap_dist > 0.5:
                vwap_desc = "trading above VWAP, bullish intraday"
            elif vwap_dist < -0.5:
                vwap_desc = "trading below VWAP, bearish intraday"
            else:
                vwap_desc = "near VWAP, no intraday edge"
            overview_parts.append(f"VWAP distance {vwap_dist:+.2f} ({vwap_desc}).")
            overview_evidence.append(_ground_claim("VERIFIED", "VWAP Distance", f"{vwap_dist:+.2f}", vwap_desc))

        # RV-IV spread (realized vs implied volatility)
        if "rv_iv_spread" in sigs:
            rv_iv = sigs["rv_iv_spread"]
            if rv_iv > 2:
                rv_iv_desc = "realized vol exceeds implied, options underpriced"
            elif rv_iv < -2:
                rv_iv_desc = "implied exceeds realized, options overpriced"
            else:
                rv_iv_desc = "RV/IV balanced, fair pricing"
            overview_parts.append(f"RV-IV spread {rv_iv:+.1f} ({rv_iv_desc}).")
            overview_evidence.append(_ground_claim("VERIFIED", "RV-IV Spread", f"{rv_iv:+.1f}", rv_iv_desc))

        # Sectors
        if sectors:
            leaders = sorted(sectors.items(), key=lambda x: x[1].get("change_pct", 0), reverse=True)
            if leaders:
                top = leaders[0]
                bottom = leaders[-1]
                overview_parts.append(f"Sector rotation: {top[0]} leads (+{top[1]['change_pct']:.1f}%), {bottom[0]} lags ({bottom[1]['change_pct']:.1f}%).")

        messages.append(_msg("hedgy", " ".join(overview_parts), overview_evidence, {"type": "market_overview"}))
    else:
        offline_parts = [f"Engine offline. Market phase: {market_phase}. No live signal data available."]
        offline_evidence = [_ground_claim("VERIFIED", "Engine", "offline", "no live signal data")]

        # Explicit neutral stance
        offline_parts.append("Holding neutral until engine comes online with live data.")
        offline_evidence.append(_ground_claim("INFERRED", "Direction", "neutral", "no data to support directional bias"))

        # Use calibration ICs to give directional color even when offline
        if calibrations:
            pos_ics = [s for s, c in calibrations.items() if c.get("ic", 0) > 0.04]
            neg_ics = [s for s, c in calibrations.items() if c.get("ic", 0) < 0]
            if pos_ics and not neg_ics:
                offline_parts.append(f"Calibration data is positive for {', '.join(pos_ics[:3])}. Wait for engine to confirm before acting.")
                offline_evidence.append(_ground_claim("INFERRED", "Calibration", f"{len(pos_ics)} positive ICs", "cautious long bias from historical fit"))
            elif neg_ics and not pos_ics:
                offline_parts.append(f"Calibration data is negative for {', '.join(neg_ics[:3])}. Defensive posture warranted.")
                offline_evidence.append(_ground_claim("INFERRED", "Calibration", f"{len(neg_ics)} negative ICs", "defensive bias from historical fit"))
            elif pos_ics and neg_ics:
                offline_parts.append(f"Mixed calibration: {', '.join(pos_ics[:2])} positive, {', '.join(neg_ics[:2])} negative. Neutral until engine confirms.")
                offline_evidence.append(_ground_claim("INFERRED", "Calibration", "mixed", "no clear direction offline"))

        if market_phase == "PRE_MARKET":
            offline_parts.append("Pre-market: review overnight gaps and earnings before the open.")
        elif market_phase == "WEEKEND":
            offline_parts.append("Weekend: review weekly performance, plan next week's watchlist levels.")

        messages.append(_msg("hedgy", " ".join(offline_parts), offline_evidence, {"type": "market_overview"}))

    # Portfolio review
    if portfolio:
        positions = portfolio.get("positions", [])
        if positions:
            total_pnl = sum(p.get("unrealized_pnl", 0) for p in positions)
            pos_count = len(positions)
            winners = [p for p in positions if p.get("unrealized_pnl", 0) > 0]
            losers = [p for p in positions if p.get("unrealized_pnl", 0) < 0]

            parts = [f"{pos_count} open positions, unrealized P&L ${total_pnl:+,.2f}."]
            port_evidence = [_ground_claim("VERIFIED", "Portfolio", f"{pos_count} positions", f"${total_pnl:+,.2f} unrealized")]

            if winners:
                best = max(winners, key=lambda p: p.get("unrealized_pnl", 0))
                parts.append(f"Best: {best['symbol']} (${best['unrealized_pnl']:+,.2f}).")
            if losers:
                worst = min(losers, key=lambda p: p.get("unrealized_pnl", 0))
                parts.append(f"Worst: {worst['symbol']} (${worst['unrealized_pnl']:+,.2f}).")

            # Concentration check
            symbols_held = [p["symbol"] for p in positions]
            tech = [s for s in symbols_held if s in ("AAPL", "NVDA", "MSFT", "GOOGL", "META", "AMZN", "AVGO", "AMD")]
            if len(tech) > len(positions) * 0.6:
                parts.append(f"Portfolio is {len(tech)}/{pos_count} tech. Consider diversifying if VIX spikes.")
                port_evidence.append(_ground_claim("INFERRED", "Concentration", f"{len(tech)}/{pos_count} tech", "correlated risk"))

            messages.append(_msg("hedgy", " ".join(parts), port_evidence, {"type": "portfolio_review"}))

    # Portfolio risk alerts (independent of engine state)
    if portfolio:
        positions = portfolio.get("positions", [])
        total_pnl = sum(p.get("unrealized_pnl", 0) for p in positions)
        equity = portfolio.get("equity", 0)
        initial = portfolio.get("initial_balance", 1)
        drawdown_pct = ((equity / max(initial, 1)) - 1) * 100 if initial > 0 else 0

        # Concentration risk
        if len(positions) == 1 and abs(positions[0].get("unrealized_pnl_pct", 0)) > 5:
            sym = positions[0]["symbol"]
            pnl_pct = positions[0].get("unrealized_pnl_pct", 0)
            messages.append(_msg("hedgy",
                f"HIGH concentration risk: 100% of portfolio in {sym}, currently {pnl_pct:+.1f}%. "
                f"Single-stock exposure at this drawdown level is dangerous. Reduce position or hedge immediately.",
                [_ground_claim("VERIFIED", "Concentration", f"100% in {sym}", "single-stock portfolio"),
                 _ground_claim("VERIFIED", "Drawdown", f"{pnl_pct:+.1f}%", "exceeds 5% single-position threshold")],
                {"type": "risk_alert", "severity": "HIGH"}))

        # Portfolio-level drawdown
        if drawdown_pct < -10:
            messages.append(_msg("hedgy",
                f"Portfolio drawdown at {drawdown_pct:.1f}%. Capital preservation takes priority. "
                f"Consider reducing exposure across the board.",
                [_ground_claim("VERIFIED", "Drawdown", f"{drawdown_pct:.1f}%", "significant capital loss")],
                {"type": "risk_alert", "severity": "HIGH"}))

    # Risk alerts for extreme engine conditions
    if engine_data:
        sigs_r = engine_data.get("signals", {})
        vix_r = engine_data.get("vix_current", 0)
        score_r = engine_data.get("score", 0)
        vpin_r = sigs_r.get("vpin", 0)
        hawkes_r = sigs_r.get("hawkes_branching", 0)
        gex_r = sigs_r.get("gex", "")

        if vix_r > 35 or (score_r < 15 and vpin_r > 0.7):
            risk_ev = [_ground_claim("VERIFIED", "VIX", f"{vix_r:.1f}", "extreme")]
            if vpin_r > 0.7:
                risk_ev.append(_ground_claim("VERIFIED", "VPIN", f"{vpin_r:.2f}", "toxic flow"))
            messages.append(_msg("hedgy",
                f"CRITICAL risk event. VIX at {vix_r:.1f}, VPIN at {vpin_r:.2f}. "
                f"This is a crash-level scenario. Flatten all positions, preserve capital.",
                risk_ev, {"type": "risk_alert", "severity": "CRITICAL"}))
        elif gex_r == "negative" and vpin_r > 0.55:
            messages.append(_msg("hedgy",
                f"GEX flipped negative with VPIN at {vpin_r:.2f}. Volatility will amplify. "
                f"Reduce exposure, tighten stops, consider hedges.",
                [_ground_claim("VERIFIED", "GEX", "negative", "vol amplification"),
                 _ground_claim("VERIFIED", "VPIN", f"{vpin_r:.2f}", "elevated informed flow")],
                {"type": "risk_alert", "severity": "HIGH"}))
        elif vix_r > 25:
            messages.append(_msg("hedgy",
                f"Elevated VIX at {vix_r:.1f}. Risk environment warrants caution. "
                f"Reduce position sizes, favor defensive names.",
                [_ground_claim("VERIFIED", "VIX", f"{vix_r:.1f}", "elevated")],
                {"type": "risk_alert", "severity": "MODERATE"}))

    # Per-ticker analysis using calibration ICs, signals, and portfolio state
    # Runs even when engine is offline if we have calibrations or portfolio
    if engine_data or calibrations or (portfolio and portfolio.get("positions")):
        sigs = engine_data.get("signals", {}) if engine_data else {}
        score = engine_data.get("score", 0) if engine_data else 0
        direction = engine_data.get("direction", "NEUTRAL") if engine_data else "NEUTRAL"
        vpin = sigs.get("vpin", 0)
        gex = sigs.get("gex", "")
        hawkes = sigs.get("hawkes_branching", 0)

        first_ticker = True  # Only attach market-wide signals to the first ticker
        for sym in watchlist_symbols[:8]:
            ticker_evidence = []
            parts = []
            action = "HOLD"
            cal = calibrations.get(sym)

            # Calibration IC drives the primary signal quality assessment
            if cal:
                ic = cal.get("ic", 0)
                horizon = cal.get("horizon", 0)
                if ic > 0.08:
                    parts.append(f"Calibration IC={ic:.4f} (strong), {horizon}min horizon. Signal quality supports trading this name.")
                    ticker_evidence.append(_ground_claim("VERIFIED", "IC", f"{ic:.4f}", f"strong signal quality, {horizon}min"))
                    if score >= 60 and direction == "LONG":
                        action = "WATCH_FOR_ENTRY"
                    elif score >= 60 and direction == "SHORT":
                        action = "AVOID"
                elif ic > 0.04:
                    parts.append(f"Calibration IC={ic:.4f} (moderate), {horizon}min horizon. Signals are usable but not high-conviction.")
                    ticker_evidence.append(_ground_claim("VERIFIED", "IC", f"{ic:.4f}", f"moderate quality, {horizon}min"))
                elif ic > 0:
                    parts.append(f"Calibration IC={ic:.4f} (weak). Signal is barely predictive for this name. Caution on any directional bets.")
                    ticker_evidence.append(_ground_claim("VERIFIED", "IC", f"{ic:.4f}", "weak, near-zero predictive value"))
                    action = "HOLD"
                else:
                    parts.append(f"Calibration IC={ic:.4f} (negative). Signals are actively wrong for this name. Do not trade based on current model.")
                    ticker_evidence.append(_ground_claim("VERIFIED", "IC", f"{ic:.4f}", "negative, model is inverted"))
                    action = "AVOID"

            # Layer in broad signal context
            if engine_data:
                if not cal:
                    # No calibration, fall back to broad signal
                    if score >= 70 and direction == "LONG":
                        parts.append(f"Broad signal bullish ({score}/100 LONG).")
                        action = "WATCH_FOR_ENTRY"
                        ticker_evidence.append(_ground_claim("VERIFIED", "Confidence", str(score), "bullish"))
                    elif score >= 70 and direction == "SHORT":
                        parts.append(f"Broad signal bearish ({score}/100 SHORT).")
                        action = "AVOID"
                        ticker_evidence.append(_ground_claim("VERIFIED", "Confidence", str(score), "bearish"))
                    elif score < 40:
                        parts.append(f"Broad signal weak ({score}/100). No edge.")
                        ticker_evidence.append(_ground_claim("VERIFIED", "Confidence", str(score), "no edge"))

                # Market-wide signal context (only on first ticker to avoid evidence duplication)
                if first_ticker:
                    if vpin > 0.55:
                        parts.append(f"VPIN at {vpin:.2f} warns of informed flow. Widen mental stops.")
                        ticker_evidence.append(_ground_claim("VERIFIED", "VPIN", f"{vpin:.2f}", "elevated informed flow"))
                    if gex == "negative":
                        parts.append("Negative GEX means moves will be amplified by dealer hedging.")
                        ticker_evidence.append(_ground_claim("VERIFIED", "GEX", "negative", "vol amplification"))
                    elif gex == "positive" and action in ("WATCH_FOR_ENTRY", "HOLD"):
                        parts.append("Positive GEX supports mean-reversion entries.")
                        ticker_evidence.append(_ground_claim("VERIFIED", "GEX", "positive", "dip-buying supported"))
                    if hawkes > 0.5:
                        parts.append(f"Hawkes at {hawkes:.2f}: defer new entries until it cools below 0.35.")
                        ticker_evidence.append(_ground_claim("VERIFIED", "Hawkes", f"{hawkes:.3f}", "self-exciting"))

                # Action downgrades still apply to all tickers (safety)
                if vpin > 0.55 and action == "WATCH_FOR_ENTRY":
                    action = "HOLD"
                if hawkes > 0.5 and action in ("WATCH_FOR_ENTRY", "BUY"):
                    action = "HOLD"

            # Portfolio position context
            if portfolio:
                held = [p for p in portfolio.get("positions", []) if p.get("symbol") == sym]
                if held:
                    pos = held[0]
                    pnl = pos.get("unrealized_pnl", 0)
                    pnl_pct = pos.get("unrealized_pnl_pct", 0)
                    parts.append(f"Holding {pos.get('qty', 0)} shares, P&L ${pnl:+,.2f} ({pnl_pct:+.1f}%).")
                    ticker_evidence.append(_ground_claim("VERIFIED", "Position", f"{pos.get('qty', 0)} sh", f"${pnl:+,.2f}"))
                    if pnl < 0 and abs(pnl_pct) > 5:
                        parts.append("Position underwater >5%. Evaluate if the thesis still holds or cut.")
                        ticker_evidence.append(_ground_claim("INFERRED", "Drawdown", f"{pnl_pct:+.1f}%", ">5% loss threshold"))
                        if action == "HOLD":
                            action = "TRIM"

            if parts:
                messages.append(_msg("hedgy", " ".join(parts), ticker_evidence,
                    {"type": "ticker_analysis", "symbol": sym, "action": action}))
                first_ticker = False

        # Fallback: if engine exists but no ticker messages were generated
        if first_ticker and engine_data:
            messages.append(_msg("hedgy",
                f"No signal data available for watchlist tickers. Score {score}/100 {direction}. Wait for signal feed to populate.",
                [_ground_claim("VERIFIED", "Confidence", str(score), f"{direction} ({engine_data.get('conviction', 'LOW')})")],
                {"type": "ticker_analysis", "symbol": "WATCHLIST", "action": "HOLD"}))

    # Action plan (reads all key signals for specific, threshold-based advice)
    actions = []
    action_evidence = []
    if engine_data:
        score = engine_data.get("score", 0)
        direction = engine_data.get("direction", "NEUTRAL")
        vix = engine_data.get("vix_current", 0)
        sigs = engine_data.get("signals", {})
        vpin = sigs.get("vpin", 0)
        gex = sigs.get("gex", "")
        hawkes = sigs.get("hawkes_branching", 0)
        momentum = sigs.get("momentum", 0)
        z_score = sigs.get("mean_reversion", 0)

        # Confidence-based actions
        if score >= 70 and direction == "LONG":
            actions.append(f"Signal is strong LONG ({score}/100). Look for pullback entries on names with IC > 0.06.")
            action_evidence.append(_ground_claim("VERIFIED", "Confidence", str(score), "above 70 threshold, bullish"))
        elif score >= 70 and direction == "SHORT":
            actions.append(f"Signal is strong SHORT ({score}/100). Reduce long exposure, tighten stops to -2% from current levels.")
            action_evidence.append(_ground_claim("VERIFIED", "Confidence", str(score), "above 70 threshold, bearish"))
        elif score < 40:
            actions.append("No edge. Stay in cash, wait for signal confluence above 60.")
            action_evidence.append(_ground_claim("VERIFIED", "Confidence", str(score), "below actionable threshold"))

        # Extreme conditions: flatten everything
        if score < 15 and vix > 35:
            actions.append(f"CRITICAL: Score {score}/100 with VIX at {vix:.1f}. Flatten all positions immediately. This is a crash scenario.")
            action_evidence.append(_ground_claim("VERIFIED", "Score+VIX", f"{score}/{vix:.1f}", "extreme crash conditions"))

        # VIX-based actions
        if vix > 35:
            actions.append(f"VIX at {vix:.1f} (>35). Extreme volatility. Flatten losers, hedge remainder, do not add new risk.")
            action_evidence.append(_ground_claim("VERIFIED", "VIX", f"{vix:.1f}", "extreme, flatten advised"))
        elif vix > 30:
            actions.append(f"VIX at {vix:.1f} (>30). Emergency risk reduction: cut position sizes by 50%, close any position down >5%.")
            action_evidence.append(_ground_claim("VERIFIED", "VIX", f"{vix:.1f}", "extreme volatility"))
        elif vix > 25:
            actions.append(f"VIX at {vix:.1f} (>25). Reduce sizes, favor hedged strategies, add defensive names (XLU, TLT).")
            action_evidence.append(_ground_claim("VERIFIED", "VIX", f"{vix:.1f}", "elevated risk"))

        # VPIN-based actions
        if vpin > 0.7:
            actions.append(f"VPIN at {vpin:.2f} (above 0.70 circuit breaker). Do not enter new positions. Informed traders are active.")
            action_evidence.append(_ground_claim("VERIFIED", "VPIN", f"{vpin:.2f}", "toxic flow threshold"))
        elif vpin > 0.55:
            actions.append(f"VPIN at {vpin:.2f} (caution zone >0.55). Widen stops, reduce size on new entries.")
            action_evidence.append(_ground_claim("VERIFIED", "VPIN", f"{vpin:.2f}", "approaching toxic threshold"))

        # GEX regime actions
        if gex == "negative" and vpin > 0.5:
            actions.append("GEX negative + VPIN elevated: vol will expand. Favor short-dated hedges or stay flat.")
            action_evidence.append(_ground_claim("PROBABLE", "GEX+VPIN", f"{gex}/{vpin:.2f}", "vol expansion setup"))
        elif gex == "positive" and z_score < -1.5:
            actions.append(f"GEX positive + Z-score at {z_score:.1f}: oversold in a dampened-vol regime. Mean-reversion buy opportunity.")
            action_evidence.append(_ground_claim("PROBABLE", "GEX+Z", f"positive/{z_score:.1f}", "mean-reversion setup"))

        # Hawkes-based actions (granular)
        if hawkes > 0.7:
            actions.append(f"Hawkes at {hawkes:.2f} (>0.70): extreme order clustering. Market is running hot. Do not chase, wait for Hawkes to drop below 0.40.")
            action_evidence.append(_ground_claim("VERIFIED", "Hawkes", f"{hawkes:.3f}", "extreme clustering"))
        elif hawkes > 0.5:
            actions.append(f"Hawkes at {hawkes:.2f} (>0.50): self-exciting flow. Avoid new entries until it settles below 0.35.")
            action_evidence.append(_ground_claim("VERIFIED", "Hawkes", f"{hawkes:.3f}", "self-exciting clustering"))
        elif hawkes > 0.35:
            actions.append(f"Hawkes at {hawkes:.2f}: moderate clustering. Entries are okay but use limit orders, not market.")
            action_evidence.append(_ground_claim("VERIFIED", "Hawkes", f"{hawkes:.3f}", "moderate, use limits"))

        # Calibration-based actions
        if calibrations:
            strong_ics = [(sym, cal["ic"]) for sym, cal in calibrations.items() if cal.get("ic", 0) > 0.07]
            weak_ics = [(sym, cal["ic"]) for sym, cal in calibrations.items() if cal.get("ic", 0) < 0]
            if strong_ics:
                names = ", ".join(f"{s} (IC={ic:.3f})" for s, ic in sorted(strong_ics, key=lambda x: -x[1])[:3])
                actions.append(f"Strongest calibration: {names}. Focus analysis and entries here.")
                action_evidence.append(_ground_claim("VERIFIED", "Calibration", names, "highest IC symbols"))
            if weak_ics:
                names = ", ".join(f"{s} (IC={ic:.3f})" for s, ic in sorted(weak_ics, key=lambda x: x[1])[:3])
                actions.append(f"Negative IC: {names}. Signals are inverted for these. Do not trade on model output.")
                action_evidence.append(_ground_claim("VERIFIED", "Calibration", names, "negative IC, model inverted"))
    else:
        if market_phase == "PRE_MARKET":
            actions.append("Pre-market. Review overnight gaps and any earnings releases before the open.")
            action_evidence.append(_ground_claim("VERIFIED", "Phase", "PRE_MARKET", "engine offline, pre-market review"))
        elif market_phase == "POST_MARKET":
            actions.append("After hours. Review today's action and set alerts for tomorrow's watchlist levels.")
            action_evidence.append(_ground_claim("VERIFIED", "Phase", "POST_MARKET", "engine offline, post-market review"))
        elif market_phase == "WEEKEND":
            actions.append("Markets closed. Review weekly performance and plan next week's focus names.")
            action_evidence.append(_ground_claim("VERIFIED", "Phase", "WEEKEND", "engine offline, weekend review"))
        else:
            actions.append("Start the engine (SIM or LIVE mode) for real-time signal analysis.")
            action_evidence.append(_ground_claim("VERIFIED", "Engine", "offline", "no live signals available"))

        # Calibration-based actions still available when engine is offline
        if calibrations:
            strong_ics = [(sym, cal["ic"]) for sym, cal in calibrations.items() if cal.get("ic", 0) > 0.07]
            if strong_ics:
                names = ", ".join(f"{s} (IC={ic:.3f})" for s, ic in sorted(strong_ics, key=lambda x: -x[1])[:3])
                actions.append(f"Strongest calibration: {names}. Focus on these when engine comes online.")
                action_evidence.append(_ground_claim("VERIFIED", "Calibration", names, "highest IC symbols"))

    # Volume-based action
    if engine_data:
        rv_act = sigs.get("relative_volume", 0)
        if rv_act > 0 and rv_act < 0.5:
            actions.append(f"Volume at {rv_act:.2f}x normal. Do not trust any signal until RV exceeds 1.0x.")
            action_evidence.append(_ground_claim("VERIFIED", "Rel Volume", f"{rv_act:.2f}x", "signals unconfirmed at low volume"))

    # Ensure at least 3 actions
    if not actions:
        actions.append("Monitor watchlist. No actionable setup right now.")
    if len(actions) < 2:
        if engine_data:
            actions.append("Set price alerts at key levels for watchlist names. React to signals, don't predict.")
        elif market_phase in ("PRE_MARKET", "POST_MARKET"):
            actions.append("Review any overnight news or earnings reports that affect your watchlist.")
        elif market_phase == "WEEKEND":
            actions.append("Review the week's P&L and adjust watchlist for Monday's session.")
        else:
            actions.append("Start the engine (SIM or LIVE mode) to get real-time signal analysis.")
    if len(actions) < 3:
        actions.append("Review position sizing. Never risk more than 2% of equity on a single trade.")

    # Ensure action_plan always has at least one evidence item
    if not action_evidence:
        if engine_data:
            action_evidence.append(_ground_claim("VERIFIED", "Confidence",
                str(engine_data.get("score", 0)),
                f"{engine_data.get('direction', 'NEUTRAL')} ({engine_data.get('conviction', 'LOW')})"))
        else:
            action_evidence.append(_ground_claim("VERIFIED", "Phase", market_phase, "current market phase"))

    messages.append(_msg("hedgy", "Here's what I'd do right now.", action_evidence,
        {"type": "action_plan", "actions": actions}))

    return messages


# ─── Main Analysis Loop ───────────────────────────────────

class HedgyAgent:
    """Autonomous analyst. Gathers user data, synthesizes grounded analysis."""

    def __init__(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    def analyze(self, user_id: int = 0) -> dict:
        """Run one full analysis cycle. Returns the chat-format output."""
        t0 = time.monotonic()
        now = datetime.now(ET)
        market_phase = self._get_market_phase(now)

        # 1. Gather user-specific data
        watchlists = _gather_user_watchlists(user_id)
        all_symbols = _gather_all_watchlist_symbols(user_id)
        portfolio = _gather_portfolio(user_id)
        portfolio_risk = _gather_portfolio_risk(user_id)

        # 2. Gather market data
        engine_data = _gather_engine_state()
        sectors = _gather_sectors()
        calibrations = _gather_calibrations(all_symbols)
        recent_alerts = _gather_recent_alerts()

        # 3. Build grounded evidence from signals
        signal_evidence = _build_grounded_signals(engine_data)

        # 4. Build LLM context (if LLM available)
        context = self._build_context(
            now, market_phase, engine_data, signal_evidence,
            watchlists, all_symbols, portfolio, portfolio_risk,
            sectors, calibrations, recent_alerts,
        )

        # 5. Try LLM synthesis, fall back to heuristics
        llm_messages = _synthesize_llm(context)
        if llm_messages:
            messages = llm_messages
            model_used = "llm"
        else:
            messages = _heuristic_messages(
                engine_data, signal_evidence, portfolio,
                sectors, all_symbols, market_phase, calibrations,
            )
            model_used = "heuristic"

        # 6. Build final output
        duration_ms = round((time.monotonic() - t0) * 1000, 1)
        output = {
            "timestamp": now.isoformat(),
            "market_phase": market_phase,
            "confidence": {
                "score": engine_data.get("score", 0) if engine_data else 0,
                "direction": engine_data.get("direction", "NEUTRAL") if engine_data else "NEUTRAL",
                "conviction": engine_data.get("conviction", "LOW") if engine_data else "LOW",
            },
            "vix": {
                "current": engine_data.get("vix_current", 0) if engine_data else 0,
                "regime": engine_data.get("vix_regime", "") if engine_data else "",
            },
            "watchlists": watchlists,
            "portfolio_summary": {
                "position_count": len(portfolio.get("positions", [])) if portfolio else 0,
                "equity": portfolio.get("equity", 0) if portfolio else 0,
                "unrealized_pnl": portfolio.get("unrealized_pnl", 0) if portfolio else 0,
                "positions": [
                    {"symbol": p["symbol"], "qty": p.get("qty", 0), "pnl": p.get("unrealized_pnl", 0)}
                    for p in (portfolio.get("positions", []) if portfolio else [])
                ],
            },
            "signal_evidence": signal_evidence,
            "messages": messages,
            "meta": {
                "model": model_used,
                "duration_ms": duration_ms,
                "symbols_analyzed": len(all_symbols),
                "next_check": self._next_check_time(now).isoformat(),
            },
        }

        # 7. Persist
        self._save(output)
        logger.info("Hedgy: %d messages, %d evidence items, %.0fms (%s)",
                     len(messages), len(signal_evidence), duration_ms, model_used)
        return output

    def _build_context(self, now, phase, engine_data, evidence, watchlists,
                       symbols, portfolio, portfolio_risk, sectors, calibrations, alerts) -> str:
        """Build structured context for the LLM."""
        parts = [f"Time: {now.strftime('%A %B %d, %Y %I:%M %p ET')}", f"Phase: {phase}"]

        # Watchlists
        for name, syms in watchlists.items():
            parts.append(f"Watchlist '{name}': {', '.join(syms)}")

        # Engine signals
        if engine_data:
            parts.append("\n--- ENGINE SIGNALS ---")
            for ev in evidence:
                parts.append(f"  [{ev['level']}] {ev['signal']} = {ev['value']} ({ev['interpretation']})")
            parts.append(f"  Composite: {engine_data.get('score', 0)}/100 {engine_data.get('direction', 'NEUTRAL')} ({engine_data.get('conviction', 'LOW')})")
        else:
            parts.append("\n--- ENGINE OFFLINE ---")

        # Portfolio
        if portfolio:
            positions = portfolio.get("positions", [])
            parts.append(f"\n--- PORTFOLIO ({len(positions)} positions, equity ${portfolio.get('equity', 0):,.2f}) ---")
            for p in positions[:10]:
                parts.append(f"  {p['symbol']}: {p.get('qty', 0)} shares @ ${p.get('entry_price', 0):.2f}, PnL ${p.get('unrealized_pnl', 0):+,.2f} ({p.get('unrealized_pnl_pct', 0):+.1f}%)")
            if portfolio_risk:
                sectors_held = portfolio_risk.get("sectors", {})
                if sectors_held:
                    parts.append(f"  Sector exposure: {', '.join(f'{k}: {v:.0f}%' for k, v in sectors_held.items() if v > 5)}")
                parts.append(f"  Drawdown: {portfolio_risk.get('drawdown_pct', 0):.1f}%")

        # Sectors
        if sectors:
            parts.append("\n--- SECTORS ---")
            for name, data in sorted(sectors.items(), key=lambda x: abs(x[1].get("change_pct", 0)), reverse=True):
                parts.append(f"  {name}: {'+' if data['change_pct'] >= 0 else ''}{data['change_pct']:.1f}%")

        # Calibrations
        if calibrations:
            parts.append("\n--- SIGNAL CALIBRATION ---")
            for sym, cal in sorted(calibrations.items()):
                ic = cal["ic"]
                quality = "strong" if ic > 0.08 else "moderate" if ic > 0.04 else "weak"
                parts.append(f"  {sym}: IC={ic:.4f} ({quality})")

        # Recent alerts
        if alerts:
            parts.append(f"\n--- RECENT ALERTS ({len(alerts)}) ---")
            for a in alerts[:5]:
                parts.append(f"  {a.get('symbol', '?')}: {a.get('type', '?')} — {a.get('message', '')[:80]}")

        return "\n".join(parts)

    def _get_market_phase(self, now: datetime) -> str:
        if now.weekday() >= 5:
            return "WEEKEND"
        t = now.hour * 60 + now.minute
        if t < 570:   return "PRE_MARKET"
        if t < 960:   return "REGULAR_HOURS"
        return "POST_MARKET"

    def _next_check_time(self, now: datetime) -> datetime:
        phase = self._get_market_phase(now)
        if phase == "REGULAR_HOURS":
            return now + timedelta(minutes=15)
        elif phase == "PRE_MARKET":
            return now.replace(hour=9, minute=30, second=0)
        else:
            nxt = now + timedelta(days=1)
            while nxt.weekday() >= 5:
                nxt += timedelta(days=1)
            return nxt.replace(hour=9, minute=15, second=0)

    def _save(self, output: dict) -> None:
        LATEST_FILE.write_text(json.dumps(output, indent=2, default=str))
        date_str = datetime.now(ET).strftime("%Y-%m-%d")
        history_file = HISTORY_DIR / f"{date_str}.json"
        history = []
        if history_file.exists():
            try:
                history = json.loads(history_file.read_text())
            except Exception:
                history = []
        history.append(output)
        history_file.write_text(json.dumps(history, indent=2, default=str))


# ─── Public API ────────────────────────────────────────────

_agent: HedgyAgent | None = None

def get_hedgy() -> HedgyAgent:
    global _agent
    if _agent is None:
        _agent = HedgyAgent()
    return _agent

def get_latest_analysis() -> dict | None:
    if LATEST_FILE.exists():
        try:
            return json.loads(LATEST_FILE.read_text())
        except Exception:
            return None
    return None

def get_history(date: str | None = None) -> list[dict]:
    if date is None:
        date = datetime.now(ET).strftime("%Y-%m-%d")
    hf = HISTORY_DIR / f"{date}.json"
    if hf.exists():
        try:
            return json.loads(hf.read_text())
        except Exception:
            return []
    return []

def run_analysis(user_id: int = 0) -> dict:
    return get_hedgy().analyze(user_id)

def hedgy_scheduled_analysis():
    try:
        run_analysis()
    except Exception:
        logger.exception("Hedgy scheduled analysis failed")
