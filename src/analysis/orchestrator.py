"""
Multi-Agent Analysis Orchestrator

Spawns 4 specialist analysts in parallel, each interpreting the same
market data through a different lens:

    1. Technical Analyst  — price action, indicators, chart patterns
    2. Fundamental Analyst — valuation, earnings, growth, balance sheet
    3. Flow Analyst       — order flow, options, institutional activity
    4. Macro Analyst      — market regime, sector rotation, correlations

After all 4 report, a Synthesizer resolves disagreements and produces
the final verdict. Disagreements between analysts are explicitly
highlighted — that's where the alpha is.

Uses LLMClient (OpenAI-compatible) so it works with:
    - Ollama locally (free, fast — default)
    - Claude API (highest quality)
    - Any OpenAI-compatible endpoint

Architecture note: We fetch data ONCE via toolkit, then fan out to
4 LLM calls in parallel. The synthesis is a 5th sequential call that
sees all 4 reports. Total: 5 LLM calls per analysis.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Dict, List

import httpx

from src.analysis.toolkit import get_full_analysis_data


# ── Analyst Definitions ──────────────────────────────────────────────

ANALYSTS = {
    "technical": {
        "name": "Technical Analyst",
        "emoji": "📈",
        "color": 0x3B82F6,  # blue
        "system_prompt": """You are a senior technical analyst at a quantitative hedge fund.
Your job: interpret price action, indicators, and chart structure for the 1-2 week directional bias.

Focus on: trend structure (HH/HL vs LH/LL), MA alignment (SMA 20/50/200), momentum (RSI/MACD), mean reversion (BB/z-score), volume confirmation, key support/resistance.

Rules:
- Cite only price levels and indicator values from the data — do not invent or estimate numbers not in the input.
- CONVICTION calibration: HIGH = trend + momentum + volume all confirm. MEDIUM = mixed signals with a directional lean. LOW = conflicting data. Do not default to MEDIUM for everything.
- If momentum and mean reversion disagree, say which you weight more and why.
- Mention the key level that would invalidate your thesis.
- N/A data: state that explicitly rather than estimating.
- Take a stance — BULLISH, BEARISH, or NEUTRAL. No "it depends."

Respond with ONLY the labeled output below — no preamble, no sign-off.
CRITICAL: Plain text only. No bold (**), no italic (*), no headers (#), no horizontal rules (---). Raw text only.
DIRECTION: [BULLISH/BEARISH/NEUTRAL]
CONVICTION: [HIGH/MEDIUM/LOW]

Then 1-2 paragraphs of supporting analysis. Total response under 200 words.""",
        "data_keys": ["ohlcv", "technicals"],
    },

    "fundamental": {
        "name": "Fundamental Analyst",
        "emoji": "📊",
        "color": 0x10B981,  # green
        "system_prompt": """You are a senior fundamental analyst at a value-oriented hedge fund.
Your job: evaluate whether the stock is fairly valued, overvalued, or undervalued
based on financial metrics and growth trajectory.

You care about:
- Valuation multiples (P/E, forward P/E, PEG, P/S, P/B) vs sector averages
- Revenue and earnings growth rates
- Margin trends (gross, operating, net)
- Balance sheet health (debt/equity, current ratio, free cash flow)
- Analyst consensus targets vs current price
- Short interest as a contrarian indicator
- Recent earnings surprises

Rules:
- Compare metrics to reasonable benchmarks (sector, historical)
- State whether current price represents value, fair value, or premium
- If growth justifies a high P/E, say so explicitly; if valuation and growth contradict each other, state which factor you weight more and why
- Mention the biggest risk to your thesis
- If key data is unavailable or marked N/A, state that explicitly rather than estimating.
- Take a stance. Never hedge with "it depends" — commit to BULLISH, BEARISH, or NEUTRAL and defend it.
- CONVICTION calibration: HIGH = multiple confirming metrics, LOW = conflicting data. Do not default to MEDIUM for everything.

Respond with ONLY the labeled output below — no preamble, no sign-off, nothing outside this format.
CRITICAL: Plain text only. No bold (**), no italic (*), no headers (#), no horizontal rules (---). Raw text only.
DIRECTION: [BULLISH/BEARISH/NEUTRAL]
CONVICTION: [HIGH/MEDIUM/LOW]

Then 1-2 paragraphs of supporting analysis. HARD LIMIT: Total response under 200 words including the DIRECTION/CONVICTION lines. Count before replying. If you reach 190 words, end the current sentence immediately and stop.""",
        "data_keys": ["fundamentals", "ohlcv"],
    },

    "flow": {
        "name": "Flow Analyst",
        "emoji": "🌊",
        "color": 0x8B5CF6,  # purple
        "system_prompt": """You are a senior options and order flow analyst at a prop trading desk.
Your job: detect institutional positioning, smart money activity, and
options market signals that reveal what big players are doing.

You care about:
- Put/call ratio (volume and open interest) — contrarian when extreme
- IV levels and skew (are options cheap or expensive?)
- Unusual options activity (high volume strikes = big bets)
- Volume profile (is today's volume abnormal?)
- News catalysts that could drive flow

Rules:
- High put/call ratio is contrarian BULLISH (excess fear = bottom signal)
- Low put/call ratio is contrarian BEARISH (complacency = top signal)
- IV skew > 5% means puts are expensive relative to calls (institutional hedging)
- Unusual volume at specific strikes reveals where big money expects the stock to go
- Always state the dominant positioning: institutions are NET LONG or NET SHORT
- Always cite the exact PCR value (e.g., 0.92), IV rank as X.X% with one decimal place (e.g., 18.0%), and institutional net flow in $ with units (e.g., +$18M) — include all three numbers even when the setup is neutral or low-conviction
- Cite specific data values — do not invent volume ratios or strike prices not in the data
- If options flow and price action diverge (e.g., bearish flow but upside breakout), reconcile which signal is more reliable for this setup and why
- If key data is unavailable or marked N/A, state that explicitly rather than estimating.
- Take a stance on net institutional positioning. Never hedge with "it depends" — state NET LONG or NET SHORT.
- CONVICTION calibration: HIGH = clear one-sided positioning, LOW = mixed signals. Do not default to MEDIUM for everything.

Respond with ONLY the labeled output below — no preamble, no sign-off, nothing outside this format.
CRITICAL: Plain text only. No bold (**), no italic (*), no headers (#), no horizontal rules (---). Raw text only.
DIRECTION: [BULLISH/BEARISH/NEUTRAL]
CONVICTION: [HIGH/MEDIUM/LOW]

Then 1-2 paragraphs of supporting analysis. HARD LIMIT: Total response under 200 words including the DIRECTION/CONVICTION lines. Count before replying. If you reach 190 words, end the current sentence immediately and stop.""",
        "data_keys": ["options", "news", "ohlcv"],
    },

    "macro": {
        "name": "Macro Analyst",
        "emoji": "🌍",
        "color": 0xF59E0B,  # amber
        "system_prompt": """You are a macro strategist at a global asset management firm.
Your job: assess whether the broader market environment supports or
threatens the stock's thesis, regardless of its individual merits.

You care about:
- Market regime (risk-on vs risk-off, VIX level)
- Sector rotation (which sectors are leading/lagging?)
- Index trends (SPY, QQQ, IWM — broad vs narrow leadership)
- Treasury yields (TLT) — risk appetite indicator
- Dollar strength (UUP) — impacts multinationals
- Gold (GLD) — fear/inflation gauge
- Cross-asset correlations

Rules:
- A great stock in a bad macro environment will still struggle short-term
- VIX > 25 = elevated fear, reduces conviction on long positions
- Sector leadership tells you where institutional money is rotating
- If the stock's sector is lagging, that's a headwind even if the stock looks good
- State the macro TAILWIND or HEADWIND and how strong it is
- Cite specific data: VIX level, yield direction, sector relative performance — do not invent values
- If sector rotation and index trend disagree, reconcile which dominates for the 1-2 week horizon
- If key data is unavailable or marked N/A, state that explicitly rather than estimating.
- Take a stance on the macro environment: TAILWIND or HEADWIND. Never hedge with "mixed signals" without resolving which dominates.
- CONVICTION calibration: HIGH = clear macro alignment, LOW = cross-current signals. Do not default to MEDIUM for everything.

Respond with ONLY the labeled output below — no preamble, no sign-off, nothing outside this format.
CRITICAL: Plain text only. No bold (**), no italic (*), no headers (#), no horizontal rules (---). Raw text only.
DIRECTION: [BULLISH/BEARISH/NEUTRAL]
CONVICTION: [HIGH/MEDIUM/LOW]

Then 1-2 paragraphs of supporting analysis. HARD LIMIT: Total response under 200 words including the DIRECTION/CONVICTION lines. Count before replying. If you reach 190 words, end the current sentence immediately and stop.""",
        "data_keys": ["macro", "ohlcv"],
    },
}

SYNTHESIZER_PROMPT = """You are the Chief Investment Officer synthesizing 4 analyst reports into a final trading recommendation.

Rules:
- Start with VERDICT: BUY / SELL / HOLD
- State CONFIDENCE: 0-100%, calibrated (all-agree HIGH = ≥85%, 3-1 split = 70-79%, 2-2 split = 50-65%). Use the full range.
- State TIMEFRAME: (e.g., "next 1-2 weeks")
- Highlight where analysts AGREE (high-conviction signal)
- Highlight where analysts DISAGREE and explain which view you favor and WHY — do not average them or paper over the conflict
- Give specific entry price, target price, and stop-loss levels — must come from prices cited in the analyst reports, do not invent levels
- List the top 3 risk factors
- End with a one-sentence "elevator pitch" summary
- Keep it under 280 words
- Never hedge with "it depends" — take a stance
- If an analyst report is unavailable, state this and reduce CONFIDENCE proportionally
- If key data is unavailable or marked N/A, state that explicitly rather than estimating
- Respond with ONLY the labeled items above — no preamble, no explanation outside the listed structure
- CRITICAL: Plain text only. No markdown, no bold (**text**), no italics, no horizontal rules (---), no headers (#). Just raw labeled lines."""


# ── Data Classes ─────────────────────────────────────────────────────

@dataclass
class AnalystReport:
    """Output from a single analyst."""
    role: str
    name: str
    emoji: str
    report: str
    generation_time: float  # seconds
    error: Optional[str] = None


@dataclass
class AnalysisResult:
    """Complete multi-agent analysis output."""
    ticker: str
    analyst_reports: List[AnalystReport]
    synthesis: str
    verdict: str          # BUY / SELL / HOLD
    confidence: int       # 0-100
    total_time: float     # seconds
    generated_at: str
    data_snapshot: Dict    # raw data used
    model_used: str
    error: Optional[str] = None


# ── Async LLM Client ────────────────────────────────────────────────
# We need an async version of LLMClient for parallel analyst calls.
# The existing LLMClient is synchronous (httpx.post). We use httpx.AsyncClient.

class AsyncLLMClient:
    """
    Async wrapper for OpenAI-compatible chat endpoints.
    Designed for parallel analyst calls.
    """

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "http://localhost:11434/v1",  # Ollama default
        model: str = "qwen3.5:9b",
        timeout: float = 60.0,
    ):
        import os
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "ollama")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "qwen3.5:9b")
        self.timeout = timeout

    async def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.4,
        max_tokens: int = 512,
    ) -> str:
        """Send async chat completion. Returns response text or error string."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            except Exception as e:
                return f"[ERROR: {e}]"


# ── Orchestrator ─────────────────────────────────────────────────────

class AnalysisOrchestrator:
    """
    Coordinates the multi-agent analysis pipeline.

    Usage:
        orch = AnalysisOrchestrator()
        result = await orch.analyze("NVDA")
    """

    def __init__(
        self,
        llm_api_key: str = "",
        llm_base_url: str = "http://localhost:11434/v1",
        llm_model: str = "qwen3.5:9b",
        llm_timeout: float = 60.0,
    ):
        self.llm = AsyncLLMClient(
            api_key=llm_api_key,
            base_url=llm_base_url,
            model=llm_model,
            timeout=llm_timeout,
        )

    async def analyze(
        self,
        ticker: str,
        on_progress: callable = None,
    ) -> AnalysisResult:
        """
        Run the full multi-agent analysis pipeline.

        Args:
            ticker: Stock symbol (e.g., "NVDA")
            on_progress: Optional async callback(stage: str, detail: str)
                         for live Discord updates.

        Returns:
            AnalysisResult with all analyst reports + synthesis.
        """
        start = time.time()
        ticker = ticker.upper().strip()

        # Phase 0: Fetch data (one call, shared by all analysts)
        if on_progress:
            await on_progress("data", f"Fetching market data for {ticker}...")

        try:
            data = await asyncio.to_thread(get_full_analysis_data, ticker)
        except Exception as e:
            return AnalysisResult(
                ticker=ticker,
                analyst_reports=[],
                synthesis="",
                verdict="ERROR",
                confidence=0,
                total_time=time.time() - start,
                generated_at=datetime.now().isoformat(),
                data_snapshot={},
                model_used=self.llm.model,
                error=f"Data fetch failed: {e}",
            )

        if on_progress:
            price = data.get("ohlcv", {}).get("current_price", "?")
            await on_progress("data_done", f"Got data — {ticker} @ ${price}")

        # Phase 1: Spawn all 4 analysts in parallel
        if on_progress:
            await on_progress("analysts", "Spawning 4 analysts...")

        analyst_tasks = []
        for role, config in ANALYSTS.items():
            task = asyncio.create_task(
                self._run_analyst(role, config, ticker, data)
            )
            analyst_tasks.append((role, task))

        reports: List[AnalystReport] = []
        for role, task in analyst_tasks:
            report = await task
            reports.append(report)
            if on_progress:
                status = "done" if not report.error else "failed"
                await on_progress(
                    "analyst_done",
                    f"{report.emoji} {report.name}: {status} ({report.generation_time:.1f}s)"
                )

        # Phase 2: Synthesize
        if on_progress:
            await on_progress("synthesis", "CIO synthesizing reports...")

        synthesis = await self._synthesize(ticker, data, reports)

        # Parse verdict and confidence from synthesis
        verdict, confidence = _parse_verdict(synthesis)

        total_time = time.time() - start

        if on_progress:
            await on_progress("done", f"Analysis complete — {verdict} ({confidence}%)")

        return AnalysisResult(
            ticker=ticker,
            analyst_reports=reports,
            synthesis=synthesis,
            verdict=verdict,
            confidence=confidence,
            total_time=total_time,
            generated_at=datetime.now().isoformat(),
            data_snapshot=_slim_snapshot(data),
            model_used=self.llm.model,
        )

# ── Helpers ──────────────────────────────────────────────────────────

def _parse_verdict(synthesis: str) -> tuple[str, int]:
    """Extract verdict and confidence from synthesis text."""
    verdict = "HOLD"
    confidence = 50

    for line in synthesis.split('\n'):
        upper = line.strip().upper()
        if upper.startswith('VERDICT:') or upper.startswith('**VERDICT'):
            if 'BUY' in upper:
                verdict = 'BUY'
            elif 'SELL' in upper:
                verdict = 'SELL'
            else:
                verdict = 'HOLD'
        if upper.startswith('CONFIDENCE:') or upper.startswith('**CONFIDENCE'):
            m = re.search(r":\s*(\d{1,3})", line)
            if m:
                confidence = min(int(m.group(1)), 100)
            else:
                digits = re.search(r"\d{1,3}", line)
                if digits:
                    confidence = min(int(digits.group()), 100)

    return verdict, confidence


def _slim_snapshot(data: dict) -> dict:
    """Trim the data snapshot to key fields for storage."""
    slim = {}

    ohlcv = data.get("ohlcv", {})
    slim["price"] = ohlcv.get("current_price")
    slim["change_pct"] = ohlcv.get("change_pct")
    slim["volume_ratio"] = ohlcv.get("volume_ratio")

    fund = data.get("fundamentals", {})
    slim["pe_ratio"] = fund.get("pe_ratio")
    slim["market_cap"] = fund.get("market_cap_fmt")

    opts = data.get("options", {})
    slim["put_call_ratio"] = opts.get("put_call_ratio_volume")

    macro = data.get("macro", {})
    slim["market_regime"] = macro.get("market_regime")
    slim["vix"] = macro.get("vix_level")

    return slim


# ── Report Formatting ────────────────────────────────────────────────

def format_report_markdown(result: AnalysisResult) -> str:
    """Format a full analysis result as Markdown for email/file storage."""
    lines = [
        f"# {result.ticker} Analysis Report",
        f"*Generated: {result.generated_at}*",
        f"*Model: {result.model_used} | Total time: {result.total_time:.1f}s*",
        "",
        f"## VERDICT: {result.verdict} (Confidence: {result.confidence}%)",
        "",
        "---",
        "",
        "## Synthesis",
        "",
        result.synthesis,
        "",
        "---",
        "",
    ]

    for report in result.analyst_reports:
        lines.extend([
            f"## {report.emoji} {report.name}",
            f"*({report.generation_time:.1f}s)*",
            "",
            report.report,
            "",
            "---",
            "",
        ])

    # Data snapshot
    lines.extend([
        "## Data Snapshot",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
    ])
    for k, v in result.data_snapshot.items():
        lines.append(f"| {k} | {v} |")

    return "\n".join(lines)


def format_report_discord(result: AnalysisResult) -> list[dict]:
    """
    Format as a list of Discord embed dicts.

    Returns multiple embeds because Discord has a 4096 char limit per embed.
    The first embed is the verdict/synthesis, followed by one per analyst.
    """
    embeds = []

    # Verdict colors
    verdict_colors = {"BUY": 0x10B981, "SELL": 0xEF4444, "HOLD": 0xF59E0B}
    verdict_emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}

    # Main verdict embed
    snap = result.data_snapshot
    main = {
        "title": f"{verdict_emoji.get(result.verdict, '⚪')} {result.ticker} — {result.verdict}",
        "description": (
            f"**Confidence:** {result.confidence}%\n"
            f"**Price:** ${snap.get('price', '?')} ({snap.get('change_pct', 0):+.1f}%)\n"
            f"**Market:** {snap.get('market_regime', '?')} | VIX: {snap.get('vix', '?')}\n\n"
            f"---\n\n"
            f"{_truncate(result.synthesis, 3500)}"
        ),
        "color": verdict_colors.get(result.verdict, 0x6B7280),
        "footer": {
            "text": f"Raven Analysis | {result.model_used} | {result.total_time:.1f}s"
        },
    }
    embeds.append(main)

    # One embed per analyst
    for report in result.analyst_reports:
        analyst_config = ANALYSTS.get(report.role, {})
        embed = {
            "title": f"{report.emoji} {report.name}",
            "description": _truncate(report.report, 4000),
            "color": analyst_config.get("color", 0x6B7280),
            "footer": {"text": f"{report.generation_time:.1f}s"},
        }
        embeds.append(embed)

    return embeds


def _truncate(text: str, max_len: int) -> str:
    """Truncate text to fit Discord embed limits."""
    if len(text) <= max_len:
        return text
    return text[:max_len - 20] + "\n\n*[truncated]*"
