"""
AI Hedge Fund Analyst v2 — Mixture of Experts

Instead of one giant prompt, runs 3 specialized expert agents in parallel:
1. FLOW EXPERT — VPIN, order flow, Kyle's Lambda, dark pool
2. OPTIONS EXPERT — GEX, IV/RV, put/call, max pain
3. MACRO EXPERT — social sentiment, congressional trades, momentum, Monte Carlo

Then a SYNTHESIZER merges their reports into one verdict.

Why this is better:
- Each expert prompt is small and focused (~100 tokens input)
- Parallel execution = ~same latency as one big call
- Each expert can be independently improved/tested
- Synthesizer sees structured analysis, not raw numbers
- Cheaper per expert (Haiku), only synthesizer needs Sonnet
"""

import os
import asyncio
import json
import time
import re
from pathlib import Path
from datetime import datetime
from typing import Optional

# Cache
_report_cache = {}
_CACHE_TTL = 30


def _get_api_key() -> str:
    """Load Anthropic API key."""
    api_key = os.environ.get('ANTHROPIC_API_KEY', '')
    if not api_key:
        key_file = Path.home() / '.secrets' / 'anthropic_api_key.txt'
        if key_file.exists():
            api_key = key_file.read_text().strip()
    return api_key


def _sanitize_symbol(symbol: str) -> str:
    return re.sub(r'[^A-Za-z0-9.\-]', '', symbol)[:10].upper()


async def _call_expert(client, name: str, system: str, data: str) -> dict:
    """Call a single expert agent. Returns structured analysis."""
    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=300,
            system=system,
            messages=[{"role": "user", "content": data}],
        )
        text = response.content[0].text
        return {"expert": name, "analysis": text, "status": "ok"}
    except Exception as e:
        return {"expert": name, "analysis": f"Error: {e}", "status": "error"}


async def _run_experts_parallel(client, symbol: str, metrics: dict,
                                 confidence: dict, monte_carlo: dict,
                                 congress_trades: list, social_data: dict) -> list:
    """Run all 3 experts in parallel using threads (anthropic SDK is sync)."""

    # Expert 1: Flow Analysis
    flow_system = """You are a flow toxicity specialist at a quantitative trading desk.
Analyze order flow data and give a 3-sentence assessment.
Format: SIGNAL: BULLISH/BEARISH/NEUTRAL | CONVICTION: HIGH/MEDIUM/LOW
Then 2-3 sentences explaining WHY. Use specific numbers. Be direct."""

    flow_data = f"""Symbol: {symbol}
VPIN: {metrics.get('vpin', 'N/A')} (0=safe, 1=toxic informed flow)
Kyle's Lambda: {metrics.get('kyle_lambda', 'N/A')} (price impact per unit volume)
Book Imbalance: {metrics.get('book_imbalance', 'N/A')} (0.5=balanced, >0.6=buy pressure)
Order Flow Trend: {metrics.get('ofi_trend', 'N/A')}
Informed Trading %: {metrics.get('informed_pct', 'N/A')}
Dark Pool Alert: {metrics.get('dark_pool_alert', False)}
Dark Pool Side: {metrics.get('dark_pool_side', 'None')}"""

    # Expert 2: Options/Positioning
    options_system = """You are a derivatives desk analyst specializing in gamma exposure and volatility.
Analyze options positioning data and give a 3-sentence assessment.
Format: SIGNAL: BULLISH/BEARISH/NEUTRAL | CONVICTION: HIGH/MEDIUM/LOW
Then 2-3 sentences on regime implications. Be specific about what the positioning means for price action."""

    options_data = f"""Symbol: {symbol}
GEX Regime: {metrics.get('gex_regime', 'N/A')} (POSITIVE=MMs dampen, NEGATIVE=MMs amplify)
IV Regime: {metrics.get('iv_regime', 'N/A')}
Put/Call Ratio: {metrics.get('put_call_ratio', 'N/A')} (>1.0 = heavy puts, <0.7 = heavy calls)
Price vs VWAP: {metrics.get('price_vs_vwap', 'N/A')}
Relative Volume: {metrics.get('relative_volume', 'N/A')}x average"""

    if confidence:
        options_data += f"""
AI Confidence Score: {confidence.get('score', 'N/A')}/100
Direction: {confidence.get('direction', 'N/A')}
Risk Level: {confidence.get('risk_level', 'N/A')}"""

    # Expert 3: Macro/Catalyst
    macro_system = """You are a macro strategist who tracks political trading, social sentiment, and catalysts.
Analyze the catalyst data and give a 3-sentence assessment.
Format: SIGNAL: BULLISH/BEARISH/NEUTRAL | CONVICTION: HIGH/MEDIUM/LOW
Then 2-3 sentences on what catalysts or risks are in play. Flag any contradictions between smart money and retail."""

    macro_parts = [f"Symbol: {symbol}"]
    macro_parts.append(f"Momentum: {metrics.get('momentum_signal', 'N/A')}")
    macro_parts.append(f"Mean Reversion: {metrics.get('mean_rev_signal', 'N/A')}")

    if monte_carlo:
        er = monte_carlo.get('expected_range', {})
        macro_parts.append(f"Monte Carlo (5d): {monte_carlo.get('probability_above', 0):.0%} up, range ${er.get('low', 0):.2f}-${er.get('high', 0):.2f}")
        macro_parts.append(f"Median drawdown: {monte_carlo.get('max_drawdown_median', 0):.1%}")

    if congress_trades:
        for t in congress_trades[:3]:
            macro_parts.append(f"Congress: {t.get('politician', '?')} ({t.get('party', '?')}) {t.get('trade_type', '?')} {t.get('amount_range', '?')}")

    if social_data:
        macro_parts.append(f"Social sentiment: {social_data.get('overall_sentiment', 'N/A')}")
        macro_parts.append(f"Tweet volume: {social_data.get('tweet_count', 0)} ({social_data.get('velocity_label', 'normal')})")
        if social_data.get('rumors'):
            macro_parts.append(f"Active rumors: {len(social_data['rumors'])}")

    macro_data = "\n".join(macro_parts)

    # Run all 3 in parallel using asyncio.to_thread (SDK is sync)
    results = await asyncio.gather(
        asyncio.to_thread(_call_expert_sync, client, "Flow", flow_system, flow_data),
        asyncio.to_thread(_call_expert_sync, client, "Options", options_system, options_data),
        asyncio.to_thread(_call_expert_sync, client, "Macro", macro_system, macro_data),
        return_exceptions=True,
    )

    expert_reports = []
    for r in results:
        if isinstance(r, Exception):
            expert_reports.append({"expert": "unknown", "analysis": str(r), "status": "error"})
        else:
            expert_reports.append(r)

    return expert_reports


def _call_expert_sync(client, name: str, system: str, data: str) -> dict:
    """Synchronous expert call (for asyncio.to_thread)."""
    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=300,
            system=system,
            messages=[{"role": "user", "content": data}],
        )
        text = response.content[0].text
        return {"expert": name, "analysis": text, "status": "ok"}
    except Exception as e:
        return {"expert": name, "analysis": f"Error: {e}", "status": "error"}


def _synthesize(client, symbol: str, expert_reports: list) -> dict:
    """Synthesizer: merges expert analyses into one verdict."""
    expert_text = "\n\n".join([
        f"=== {r['expert']} EXPERT ===\n{r['analysis']}"
        for r in expert_reports
        if r['status'] == 'ok'
    ])

    prompt = f"""You are a quantitative research synthesizer. Three specialist analysts just gave you their assessments on {symbol}. Synthesize them into one research signal. This is for educational and informational purposes — not investment advice.

{expert_text}

Generate EXACTLY this format:

SIGNAL: BULLISH / BEARISH / NEUTRAL
CONFIDENCE: [0-100]%
TIMEFRAME: [INTRADAY / SWING (1-5d) / POSITION (1-4w)]

SYNTHESIS:
[4-5 sentences combining all expert views. Where experts disagree, explain which carries more weight and why. Reference specific levels from the data.]

KEY RISKS:
- [Risk 1]
- [Risk 2]

WATCH LIST:
- [Key level or event to monitor]
- [Secondary catalyst or threshold]

DISCLAIMER:
AI-generated research signal for educational purposes. Not financial advice.

Rules: Be direct and data-driven. Use numbers. Use hedging language where uncertainty exists. Under 200 words total."""

    try:
        response = client.messages.create(
            model="claude-sonnet-4-6-latest",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.content[0].text

        # Parse verdict (supports both SIGNAL: and VERDICT: headers)
        verdict = "NEUTRAL"
        conf = 50
        timeframe = "SWING"
        for line in text.split('\n'):
            lu = line.strip().upper()
            if lu.startswith('SIGNAL:') or lu.startswith('VERDICT:'):
                if 'BULLISH' in lu or 'BUY' in lu:
                    verdict = 'BULLISH'
                elif 'BEARISH' in lu or 'SELL' in lu:
                    verdict = 'BEARISH'
                else:
                    verdict = 'NEUTRAL'
            if lu.startswith('CONFIDENCE:'):
                try:
                    conf = int(''.join(c for c in line if c.isdigit())[:3])
                except:
                    conf = 50
            if lu.startswith('TIMEFRAME:'):
                if 'INTRADAY' in lu:
                    timeframe = 'INTRADAY'
                elif 'POSITION' in lu:
                    timeframe = 'POSITION'
                else:
                    timeframe = 'SWING'

        return {
            'verdict': verdict,
            'confidence': conf,
            'timeframe': timeframe,
            'synthesis': text,
        }
    except Exception as e:
        return {
            'verdict': 'NEUTRAL',
            'confidence': 50,
            'timeframe': 'SWING',
            'synthesis': f"Synthesis failed: {e}",
        }


async def generate_report_moe(
    symbol: str,
    metrics: dict,
    confidence: dict = None,
    monte_carlo: dict = None,
    congress_trades: list = None,
    social_data: dict = None,
) -> dict:
    """
    Generate a Mixture-of-Experts AI analyst report.

    Runs 3 expert agents in parallel (Haiku, cheap),
    then synthesizes with one Sonnet call.

    Total cost: ~$0.005 per report (3× Haiku + 1× Sonnet)
    Total latency: ~2-3 seconds (parallel experts + synthesizer)
    """
    symbol = _sanitize_symbol(symbol)
    if not symbol:
        return {"error": "Invalid symbol"}

    # Check cache
    cache_key = f"moe_{symbol}_{int(time.time() // _CACHE_TTL)}"
    if cache_key in _report_cache:
        cached = _report_cache[cache_key].copy()
        cached['cached'] = True
        return cached

    api_key = _get_api_key()
    if not api_key:
        # Fall back to the old rule-based report
        from src.analyst import _rule_based_report
        return _rule_based_report(symbol, metrics, confidence, monte_carlo, congress_trades)

    import anthropic
    client = anthropic.Anthropic(api_key=api_key)

    # Run experts in parallel
    expert_reports = await _run_experts_parallel(
        client, symbol, metrics or {},
        confidence, monte_carlo,
        congress_trades or [], social_data or {},
    )

    # Synthesize
    synthesis = await asyncio.to_thread(
        _synthesize, client, symbol, expert_reports
    )

    report = {
        'symbol': symbol,
        'verdict': synthesis['verdict'],
        'confidence': synthesis['confidence'],
        'timeframe': synthesis['timeframe'],
        'report': synthesis['synthesis'],
        'experts': {r['expert']: r['analysis'] for r in expert_reports},
        'engine': 'mixture-of-experts',
        'model_breakdown': {
            'experts': 'claude-haiku-4-5-20251001 (3 parallel calls)',
            'synthesizer': 'claude-sonnet-4-6-latest (1 call)',
        },
        'timestamp': datetime.now().isoformat(),
        'cached': False,
    }

    _report_cache[cache_key] = report
    return report
