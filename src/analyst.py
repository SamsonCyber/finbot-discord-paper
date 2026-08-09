"""
AI Hedge Fund Analyst — Claude-powered synthesis engine.

Takes all available quant metrics, scanner data, congressional trades,
and Monte Carlo projections, then generates a real-time BUY/SELL/HOLD
report with natural language reasoning.

Uses Claude Haiku for speed + cost efficiency (~$0.003 per report).
Falls back to rule-based templates if API is unavailable.
"""

import os
import json
import time
from pathlib import Path
from datetime import datetime

# Cache to avoid spamming API — reports valid for 30 seconds
_report_cache = {}
_CACHE_TTL = 30


def _sanitize_symbol(symbol: str) -> str:
    """Strip symbol to alphanumeric only — defense against prompt injection."""
    import re
    return re.sub(r'[^A-Za-z0-9.\-]', '', symbol)[:10].upper()


def generate_report(
    symbol: str,
    metrics: dict,
    confidence: dict = None,
    monte_carlo: dict = None,
    congress_trades: list = None,
    scanner_hits: list = None,
) -> dict:
    """
    Generate an AI synthesis report for a given symbol.

    Args:
        symbol: Ticker symbol
        metrics: Current engine metrics (VPIN, GEX, etc.)
        confidence: Output from compute_confidence()
        monte_carlo: Output from run_simulation()
        congress_trades: Recent congressional trades for this ticker
        scanner_hits: Scanner presets this ticker appeared in

    Returns:
        Report dict with verdict, confidence, sections, and full text.
    """
    # SECURITY: Sanitize symbol before it enters any prompt
    symbol = _sanitize_symbol(symbol)
    if not symbol:
        return {"error": "Invalid symbol", "verdict": "N/A", "confidence": 0, "sections": [], "text": "Invalid symbol provided."}

    cache_key = f"{symbol}_{int(time.time() // _CACHE_TTL)}"
    if cache_key in _report_cache:
        return _report_cache[cache_key]

    # Build the context for Claude
    context = _build_context(symbol, metrics, confidence, monte_carlo, congress_trades, scanner_hits)

    # Try Claude API first, fall back to rule-based
    try:
        report = _call_claude(symbol, context)
    except Exception as e:
        report = _rule_based_report(symbol, metrics, confidence, monte_carlo, congress_trades)
        report['engine'] = 'rule-based'
        report['api_error'] = str(e)

    report['disclaimer'] = "AI-generated research for educational purposes only. Not financial advice. Do not use as the sole basis for investment decisions."
    _report_cache[cache_key] = report
    return report


def _build_context(symbol, metrics, confidence, monte_carlo, congress_trades, scanner_hits):
    """Build a structured context string for the AI."""
    sections = []

    sections.append(f"SYMBOL: {symbol}")
    sections.append(f"TIME: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Quant metrics
    if metrics:
        sections.append(f"""
SMART MONEY & ORDER FLOW:
- Smart Money Activity (VPIN): {metrics.get('vpin', 'N/A')} (0=safe, 1=informed traders active)
- Market Depth: {metrics.get('kyle_lambda', 'N/A')} (how much orders move price)
- Informed Trading %: {metrics.get('informed_pct', 'N/A')}
- Order Book Pressure: {metrics.get('book_imbalance', 'N/A')} (0.5=balanced, >0.6=buy pressure, <0.4=sell pressure)
- Buy/Sell Pressure: {metrics.get('ofi_trend', 'N/A')}
- Institutional Activity: {metrics.get('dark_pool_alert', False)}, Side: {metrics.get('dark_pool_side', 'None')}

MARKET STRUCTURE:
- Stability: {metrics.get('gex_regime', 'N/A')} (POSITIVE=dips tend to bounce, NEGATIVE=moves extend)
- Expected Volatility: {metrics.get('iv_regime', 'N/A')}
- Hedging Sentiment: {metrics.get('put_call_ratio', 'N/A')} (>1.0=heavy hedging/fear, <0.7=complacent)
- Price vs Average: {metrics.get('price_vs_vwap', 'N/A')}

MOMENTUM:
- Momentum Signal: {metrics.get('momentum_signal', 'N/A')}
- Mean Reversion Signal: {metrics.get('mean_rev_signal', 'N/A')}
- Relative Volume: {metrics.get('relative_volume', 'N/A')}x average
""")

    # AI Confidence Score
    if confidence:
        sections.append(f"""
AI CONFIDENCE SCORE:
- Score: {confidence.get('score', 'N/A')}/100
- Direction: {confidence.get('direction', 'N/A')}
- Conviction: {confidence.get('conviction', 'N/A')}
- Risk Level: {confidence.get('risk_level', 'N/A')}
- Summary: {confidence.get('summary', 'N/A')}
""")

    # Monte Carlo
    if monte_carlo:
        er = monte_carlo.get('expected_range', {})
        sections.append(f"""
MONTE CARLO PROJECTION (5-day, 1000 paths):
- Probability price goes UP: {monte_carlo.get('probability_above', 'N/A'):.1%}
- Probability price goes DOWN: {monte_carlo.get('probability_below', 'N/A'):.1%}
- Expected range: ${er.get('low', 0):.2f} - ${er.get('high', 0):.2f}
- Median expected return: {monte_carlo.get('expected_return', 0):.2%}
- Median max drawdown: {monte_carlo.get('max_drawdown_median', 0):.2%}
""")

    # Congressional trades
    if congress_trades:
        trades_str = "\n".join([
            f"  - {t.get('politician', '?')} ({t.get('party', '?')}) {t.get('trade_type', '?')} {t.get('amount_range', '?')} on {t.get('trade_date', '?')}"
            for t in congress_trades[:5]
        ])
        sections.append(f"""
CONGRESSIONAL TRADING (recent):
{trades_str}
""")

    # Scanner hits
    if scanner_hits:
        sections.append(f"""
SCANNER ALERTS: This ticker appeared in: {', '.join(scanner_hits)}
""")

    return "\n".join(sections)


def _call_claude(symbol, context):
    """Call Claude Haiku for synthesis report."""
    import anthropic

    # Load API key
    api_key = os.environ.get('ANTHROPIC_API_KEY', '')
    if not api_key:
        key_file = Path.home() / '.secrets' / 'anthropic_api_key.txt'
        if key_file.exists():
            api_key = key_file.read_text().strip()

    if not api_key:
        raise ValueError("No Anthropic API key found")

    client = anthropic.Anthropic(api_key=api_key)

    prompt = f"""You are a research analyst writing a stock analysis report for {symbol}. Your audience is retail traders who hold common stock — they do NOT trade options. Write in plain English. Never use options jargon (gamma, IV, puts, calls, Greeks, strikes). This is for educational purposes — not investment advice.

{context}

Generate a report with EXACTLY this structure (use these exact headers):

SIGNAL: [BULLISH / BEARISH / NEUTRAL] ({symbol})
CONFIDENCE: [0-100]%

SMART MONEY:
[2-3 sentences on whether institutional/informed traders are buying or selling, and what order flow shows]

MARKET STRUCTURE:
[2-3 sentences on whether the market is stable (dips bounce) or volatile (moves extend), and what hedging levels suggest about fear/complacency]

MOMENTUM:
[1-2 sentences on price trend direction and strength]

RISK FACTORS:
[2-3 bullet points of key risks for someone holding shares]

WHAT THIS MEANS FOR YOUR SHARES:
[3-4 sentences in plain English. If you own shares, should you hold, add, or reduce? If you're looking to buy, is now a good entry? Be specific about price levels from the data.]

DISCLAIMER:
This analysis is AI-generated for educational purposes. It is not financial advice and should not be the sole basis for any investment decision.

Rules:
- Write for stock traders, not options traders. No jargon.
- "Smart money activity" not "VPIN". "Market stability" not "GEX". "Expected volatility" not "IV".
- Be direct and data-driven, not vague
- Mention specific price levels and numbers from the data
- Use hedging language where uncertainty exists ("data suggests", "signals point to")
- If congressional trading conflicts with other signals, highlight it as a yellow flag
- Keep total response under 250 words"""

    response = client.messages.create(
        model="claude-sonnet-4-6-latest",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text

    # Parse verdict from response (supports both SIGNAL: and VERDICT: headers)
    verdict = "HOLD"
    conf = 50
    for line in text.split('\n'):
        line_upper = line.strip().upper()
        if line_upper.startswith('SIGNAL:') or line_upper.startswith('VERDICT:'):
            if 'BULLISH' in line_upper or 'BUY' in line_upper:
                verdict = 'BULLISH'
            elif 'BEARISH' in line_upper or 'SELL' in line_upper:
                verdict = 'BEARISH'
            else:
                verdict = 'NEUTRAL'
        if line_upper.startswith('CONFIDENCE:'):
            try:
                conf = int(''.join(c for c in line if c.isdigit())[:3])
            except:
                conf = 50

    return {
        'symbol': symbol,
        'verdict': verdict,
        'confidence': conf,
        'report': text,
        'engine': 'claude-haiku',
        'timestamp': datetime.now().isoformat(),
        'cached': False,
    }


def _rule_based_report(symbol, metrics, confidence, monte_carlo, congress_trades):
    """Fallback rule-based report when API is unavailable."""
    verdict = 'NEUTRAL'
    conf = 50
    reasons = []

    if confidence:
        score = confidence.get('score', 50)
        direction = confidence.get('direction', 'NEUTRAL')
        if score >= 65 and direction == 'LONG':
            verdict = 'BULLISH'
            conf = score
        elif score <= 35 and direction == 'SHORT':
            verdict = 'BEARISH'
            conf = 100 - score
        else:
            verdict = 'NEUTRAL'
            conf = 50

    if metrics:
        vpin = metrics.get('vpin', 0.5)
        gex = metrics.get('gex_regime', 'NEUTRAL')
        ofi = metrics.get('ofi_trend', 'NEUTRAL')

        if vpin < 0.3:
            reasons.append(f"VPIN is low ({vpin:.2f}) — safe trading environment")
        elif vpin > 0.6:
            reasons.append(f"VPIN is elevated ({vpin:.2f}) — informed traders may be active")

        if gex == 'POSITIVE':
            reasons.append("Positive GEX regime — market makers dampening volatility")
        elif gex == 'NEGATIVE':
            reasons.append("Negative GEX regime — expect amplified price moves")

        if ofi == 'ACCUMULATING':
            reasons.append("Order flow shows accumulation (net buying pressure)")
        elif ofi == 'DISTRIBUTING':
            reasons.append("Order flow shows distribution (net selling pressure)")

    if monte_carlo:
        prob_up = monte_carlo.get('probability_above', 0.5)
        er = monte_carlo.get('expected_range', {})
        reasons.append(f"Monte Carlo: {prob_up:.0%} probability of price increase, range ${er.get('low', 0):.2f}-${er.get('high', 0):.2f}")

    if congress_trades:
        buys = sum(1 for t in congress_trades if t.get('trade_type') == 'Purchase')
        sells = sum(1 for t in congress_trades if t.get('trade_type') == 'Sale')
        if buys > sells:
            reasons.append(f"Congress: {buys} buys vs {sells} sells — politicians are buying")
        elif sells > buys:
            reasons.append(f"Congress: {sells} sells vs {buys} buys — politicians are exiting")

    report_lines = [
        f"SIGNAL: {verdict} ({symbol})",
        f"CONFIDENCE: {conf}%",
        "",
        "ANALYSIS:",
    ]
    for r in reasons:
        report_lines.append(f"- {r}")

    if not reasons:
        report_lines.append("- Insufficient data for detailed analysis. Start a SIM or LIVE session for real-time metrics.")

    report_lines.append("")
    risk = confidence.get('risk_level', 'MODERATE') if confidence else 'UNKNOWN'
    report_lines.append(f"RISK LEVEL: {risk}")
    report_lines.append("")
    report_lines.append("This analysis is AI-generated for educational purposes. Not financial advice.")

    return {
        'symbol': symbol,
        'verdict': verdict,
        'confidence': conf,
        'report': '\n'.join(report_lines),
        'engine': 'rule-based',
        'timestamp': datetime.now().isoformat(),
        'cached': False,
    }
