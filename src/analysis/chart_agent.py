"""
Chart Pattern Recognition Agent

Uses an LLM to analyze OHLCV data + technical indicators and identify
chart patterns, support/resistance levels, trend direction, and
actionable trade setups.

Architecture: Sends a structured prompt with the last 50 bars and
current indicator readings. The LLM responds with JSON that gets
parsed into a ChartAnalysis dataclass. Falls back to regex extraction
if the LLM doesn't return clean JSON.

Uses AsyncLLMClient from orchestrator.py so it works with:
    - Ollama locally (free, fast — default)
    - Claude API (highest quality)
    - Any OpenAI-compatible endpoint
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List

import httpx

from src.analysis.orchestrator import AsyncLLMClient

log = logging.getLogger("chart-agent")


# ── LLM selection ───────────────────────────────────────────────────
#
# Chart narratives default to Anthropic Haiku 4.5 when an API key is
# available — local 7-9B models often ignore the hard rules in our
# prompts (resistance must be above price, must reconcile with TA
# consensus, etc.) and we measured real hallucinations in production.
# Haiku 4.5 follows the rules and costs roughly $0.003 per !chart MTF
# call (4 LLM hops at ~600 input / ~250 output tokens each).
#
# Fallback chain:
#   1. ANTHROPIC_API_KEY env var       → Anthropic Haiku 4.5
#   2. ~/.secrets/anthropic_api_key.txt → Anthropic Haiku 4.5
#   3. Otherwise                        → Ollama via AsyncLLMClient
#
# Override the model with ANTHROPIC_CHART_MODEL (e.g. claude-sonnet-4-6
# for higher quality) or OLLAMA_CHART_MODEL for the local fallback.

_ANTHROPIC_DEFAULT_MODEL = "claude-haiku-4-5-20251001"
_ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
_ANTHROPIC_VERSION = "2023-06-01"


class _AnthropicChatClient:
    """Async wrapper around the Anthropic Messages API.

    Mirrors AsyncLLMClient.chat() so the rest of chart_agent doesn't have
    to know which backend it's talking to. Returns "[ERROR: ...]" on
    failure exactly like AsyncLLMClient does, so existing error checks
    keep working.

    No prompt caching: Haiku 4.5 requires a 2048-token minimum for the
    cache_control marker to engage, and our system prompts are ~400-500
    tokens each. If we later switch to Sonnet/Opus (1024-token minimum),
    revisit and wrap system_prompt blocks with cache_control.
    """

    backend = "anthropic"

    def __init__(self, api_key: str, model: str, timeout: float = 60.0):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    async def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.4,
        max_tokens: int = 512,
    ) -> str:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                resp = await client.post(
                    _ANTHROPIC_API_URL,
                    headers={
                        "x-api-key": self.api_key,
                        "anthropic-version": _ANTHROPIC_VERSION,
                        "content-type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                        "system": system_prompt,
                        "messages": [{"role": "user", "content": user_prompt}],
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                blocks = data.get("content", [])
                text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
                return text or "[ERROR: empty response]"
            except httpx.HTTPStatusError as e:
                # Surface the API error body so misconfig (bad key, model)
                # shows up in Discord instead of a vague timeout.
                body = e.response.text[:200] if e.response is not None else ""
                return f"[ERROR: anthropic {e.response.status_code if e.response else '?'} {body}]"
            except Exception as e:
                return f"[ERROR: {e}]"


def _load_anthropic_key() -> str:
    """Resolve the Anthropic API key from env or the standard secrets file."""
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key
    secret_path = Path.home() / ".secrets" / "anthropic_api_key.txt"
    if secret_path.exists():
        try:
            return secret_path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""
    return ""


def _get_chart_llm(timeout: float = 60.0):
    """Pick the best available LLM for chart narratives.

    Returns either _AnthropicChatClient or AsyncLLMClient. Both expose
    ``async def chat(system_prompt, user_prompt, temperature, max_tokens)``.
    """
    key = _load_anthropic_key()
    if key:
        model = os.environ.get("ANTHROPIC_CHART_MODEL", _ANTHROPIC_DEFAULT_MODEL)
        return _AnthropicChatClient(api_key=key, model=model, timeout=timeout)
    chart_model = os.environ.get("OLLAMA_CHART_MODEL", "qwen2.5:7b")
    return AsyncLLMClient(model=chart_model, timeout=timeout)


# ── System Prompt ───────────────────────────────────────────────────

CHART_SYSTEM_PROMPT = """You are an expert technical chart analyst at a quantitative hedge fund. Precise, evidence-based, never speculate beyond the data.

CONTEXT: Markets trend up ~55% of days. Default to SIDEWAYS (not DOWNTREND) without clear lower lows. Let price action speak.

Analyze for ALL patterns at every scale — most charts have 2-4 overlapping, list them all:
- Classic: H&S, inverse H&S, double/triple top/bottom, cup & handle, rounding top/bottom
- Continuation: triangles (ascending/descending/symmetric), wedges (rising/falling), flags, pennants
- Candlestick: engulfing, doji, hammer, shooting star, morning/evening star
- Key levels: support, resistance, trendlines, MA confluences; confirm with volume

Rules:
- Only cite patterns with clear evidence — never hallucinate
- Confidence 0.0-1.0, calibrated (0.7 = correct 70% of time), use full range
- Support/resistance must be actual prices from the data
- Trade setups require entry, target, and invalidation levels
- No clear pattern: "patterns": [] is valid
- Contradicting patterns across scales: reconcile which timeframe takes precedence for 1-2 week hold
- Trend: take a stance — UPTREND, DOWNTREND, SIDEWAYS, BREAKOUT, or BREAKDOWN. No hedging.
- N/A data: state explicitly in key_observation that data is unavailable rather than estimating. Set confidence < 0.5.

Respond with valid JSON matching this exact schema:
{
    "patterns": [
        {
            "name": "pattern name",
            "type": "REVERSAL|CONTINUATION|BILATERAL",
            "confidence": 0.0-1.0,
            "description": "brief description",
            "price_levels": {"neckline": 0.0, "target": 0.0}
        }
    ],
    "support_levels": [float, ...],
    "resistance_levels": [float, ...],
    "trend": "UPTREND|DOWNTREND|SIDEWAYS|BREAKOUT|BREAKDOWN",
    "trend_strength": "STRONG|MODERATE|WEAK",
    "key_observation": "one-sentence summary",
    "trade_setup": "entry/target/stop or 'No clear setup'",
    "risk_level": "LOW|MEDIUM|HIGH"
}

OUTPUT RULES:
- Begin with {, end with }. No other text.
- Raw JSON only, no markdown fences.
- Pattern descriptions ≤15 words. Trade_setup ≤25 words.
- Max 3 patterns. Total response under 350 words."""


QUICK_READ_SYSTEM_PROMPT = """You are a senior technical analyst giving a quick chart read.
Plain text only — no JSON, no bullet points, no headers, no markdown.
Format your response as: exactly 3 sentences — (1) trend+evidence, (2) support/resistance prices, (3) verdict.

HARD RULES:
1. Level check: resistance MUST be ABOVE current price; support MUST be BELOW. Use labelled levels from the data verbatim. "Former resistance now support" sits below current price — call it flipped resistance. Never claim price broke above a level still above it.
2. TA Consensus: your trend assessment must agree OR explicitly reconcile. Do not silently contradict.
3. Cite specific prices from the data only — do not invent round-number levels.
4. N/A data: state that explicitly rather than estimating.
5. Take a stance — concrete directional verdict. Never hedge with "could go either way."
6. STRUCTURE: Exactly 3 sentences, under 75 words total. S1 (≤28 words): trend + evidence. S2 (≤22 words): support and resistance prices. S3 (≤12 words): buyer, seller, or avoid verdict.

N/A FALLBACK: Keep 3-sentence structure. S1 = direction from available evidence or 'no directional edge'. S2 = available levels or 'support/resistance unavailable'. S3 = verdict.

CONVICTION calibration: proportional to signal alignment. Confirming = direct stance. Mixed = name the tipping factor. Do not default to MEDIUM for everything.

Markets trend up ~55% of days. Default to SIDEWAYS not bearish without clear lower lows."""


# ── Data Classes ────────────────────────────────────────────────────

@dataclass
class ChartAnalysis:
    """Structured output from chart pattern analysis."""
    ticker: str
    patterns: List[dict]          # [{name, type, confidence, description, price_levels}]
    support_levels: List[float]
    resistance_levels: List[float]
    trend: str                    # UPTREND, DOWNTREND, SIDEWAYS, BREAKOUT, BREAKDOWN
    trend_strength: str           # STRONG, MODERATE, WEAK
    key_observation: str          # one-sentence summary
    trade_setup: str              # actionable setup if any
    risk_level: str               # LOW, MEDIUM, HIGH
    generation_time: float
    error: Optional[str] = None
    # Token analysis (populated when tokenizer is available)
    token_sequence: Optional[List[str]] = None    # recent token names
    token_pattern: Optional[str] = None           # named multi-candle pattern
    token_trend_bias: Optional[dict] = None       # {bullish_prob, bearish_prob, neutral_prob, n, direction}


# ── Chart Agent ─────────────────────────────────────────────────────

class ChartAgent:
    """
    AI-powered chart pattern recognition agent.

    Usage:
        agent = ChartAgent()
        result = await agent.analyze("NVDA", ohlcv_bars, indicators)
    """

    def __init__(
        self,
        llm_api_key: str = "",
        llm_base_url: str = "http://localhost:11434/v1",
        llm_model: str = "",
    ):
        import os
        model = llm_model or os.environ.get("OLLAMA_CHART_MODEL", "qwen2.5:7b")
        self.llm = AsyncLLMClient(
            api_key=llm_api_key,
            base_url=llm_base_url,
            model=model,
            timeout=90.0,
        )
        # Lazy-load candle tokenizer (auto-fits on first use)
        self._tokenizer = None
        self._tokenizer_failed = False

    async def analyze(
        self,
        ticker: str,
        ohlcv: list[dict],
        indicators: dict,
    ) -> ChartAnalysis:
        """
        Analyze OHLCV data + indicators for chart patterns.

        Args:
            ticker: Stock symbol (e.g., "NVDA")
            ohlcv: List of bar dicts with keys: date, open, high, low, close, volume
                   Should be chronologically ordered (oldest first).
            indicators: Dict with current indicator readings, e.g.:
                {
                    "rsi": 62.5,
                    "macd": {"macd": 1.2, "signal": 0.8, "histogram": 0.4},
                    "bollinger": {"upper": 150, "middle": 140, "lower": 130, "position": 0.75},
                    "adx": 28.5,
                    "volume_trend": "INCREASING",
                    "sma_20": 142.5,
                    "sma_50": 138.0,
                    "sma_200": 125.0,
                }

        Returns:
            ChartAnalysis with identified patterns, levels, and trade setup.
        """
        start = time.time()
        ticker = ticker.upper().strip()

        # Run token analysis before LLM call (fast, ~1ms)
        token_analysis = self._run_token_analysis(ohlcv)

        # Build the prompt with last 50 bars + token context
        user_prompt = self._build_prompt(ticker, ohlcv, indicators, token_analysis)

        try:
            raw = await self.llm.chat(
                system_prompt=CHART_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.3,
                max_tokens=1024,
            )
        except Exception as e:
            return ChartAnalysis(
                ticker=ticker,
                patterns=[],
                support_levels=[],
                resistance_levels=[],
                trend="SIDEWAYS",
                trend_strength="WEAK",
                key_observation="Analysis failed",
                trade_setup="No setup — analysis error",
                risk_level="HIGH",
                generation_time=time.time() - start,
                error=f"LLM call failed: {e}",
            )

        # Parse LLM response into structured data
        analysis = self._parse_response(ticker, raw, time.time() - start)

        # Attach token analysis — only populate bias when signal is meaningful
        if token_analysis is not None:
            analysis.token_sequence = token_analysis.token_names
            analysis.token_pattern = token_analysis.pattern_match
            t = token_analysis.transition
            analysis.token_trend_bias = {
                "bullish_prob": t.bullish_prob,
                "bearish_prob": t.bearish_prob,
                "neutral_prob": t.neutral_prob,
                "n": t.sample_size,
                "direction": t.dominant_direction,
                "confidence": t.confidence,
                "signal_quality": token_analysis.signal_quality,
                "streak": token_analysis.streak,
                "momentum": token_analysis.momentum_context,
                "regime": token_analysis.regime_bias,
                "transformer": token_analysis.transformer_pred,
            }

        return analysis

    def _run_token_analysis(self, ohlcv: list[dict]):
        """Run K-Means candle tokenization on OHLCV bars.

        Returns TokenAnalysis or None if tokenizer unavailable/fails.
        Lazy-loads tokenizer on first call.
        """
        if self._tokenizer_failed:
            return None

        try:
            if self._tokenizer is None:
                from src.models.token_chart import CandleTokenizer
                self._tokenizer = CandleTokenizer.load_or_fit()

            from src.models.token_chart import analyze_bars
            return analyze_bars(ohlcv, self._tokenizer)
        except Exception as e:
            log.warning(f"Token analysis unavailable: {e}")
            self._tokenizer_failed = True
            return None

    def _build_prompt(
        self,
        ticker: str,
        ohlcv: list[dict],
        indicators: dict,
        token_analysis=None,
    ) -> str:
        """Build the user prompt with OHLCV bars and indicator readings."""
        # Take last 50 bars
        bars = ohlcv[-50:] if len(ohlcv) > 50 else ohlcv

        # Format bars as a compact table
        bar_lines = ["Date       | Open    | High    | Low     | Close   | Volume"]
        bar_lines.append("-" * 70)
        for bar in bars:
            bar_lines.append(
                f"{bar.get('date', 'N/A'):10} | "
                f"{bar.get('open', 0):>7.2f} | "
                f"{bar.get('high', 0):>7.2f} | "
                f"{bar.get('low', 0):>7.2f} | "
                f"{bar.get('close', 0):>7.2f} | "
                f"{bar.get('volume', 0):>10}"
            )

        bars_text = "\n".join(bar_lines)

        # Format indicators
        ind_lines = ["Current Technical Indicators:"]

        rsi = indicators.get("rsi")
        if rsi is not None:
            zone = "OVERBOUGHT" if rsi > 70 else "OVERSOLD" if rsi < 30 else "NEUTRAL"
            ind_lines.append(f"  RSI(14): {rsi:.1f} ({zone})")

        macd = indicators.get("macd")
        if isinstance(macd, dict):
            ind_lines.append(
                f"  MACD: {macd.get('macd', 0):.3f} | "
                f"Signal: {macd.get('signal', 0):.3f} | "
                f"Histogram: {macd.get('histogram', 0):.3f}"
            )

        boll = indicators.get("bollinger")
        if isinstance(boll, dict):
            ind_lines.append(
                f"  Bollinger Bands: Upper={boll.get('upper', 0):.2f} | "
                f"Middle={boll.get('middle', 0):.2f} | "
                f"Lower={boll.get('lower', 0):.2f} | "
                f"Position={boll.get('position', 0):.2f} (0=lower band, 1=upper band)"
            )

        adx = indicators.get("adx")
        if adx is not None:
            strength = "STRONG TREND" if adx > 25 else "WEAK/NO TREND"
            ind_lines.append(f"  ADX: {adx:.1f} ({strength})")

        vol_trend = indicators.get("volume_trend")
        if vol_trend:
            ind_lines.append(f"  Volume Trend: {vol_trend}")

        for ma_key in ["sma_20", "sma_50", "sma_200"]:
            val = indicators.get(ma_key)
            if val is not None:
                ind_lines.append(f"  {ma_key.upper().replace('_', ' ')}: {val:.2f}")

        # Include any extra indicators the caller passed
        known_keys = {"rsi", "macd", "bollinger", "adx", "volume_trend", "sma_20", "sma_50", "sma_200"}
        for key, val in indicators.items():
            if key not in known_keys:
                ind_lines.append(f"  {key}: {val}")

        indicators_text = "\n".join(ind_lines)

        # Current price context
        if bars:
            last = bars[-1]
            first = bars[0]
            price_range = f"Price range over {len(bars)} bars: {first.get('date', '?')} to {last.get('date', '?')}"
            current = f"Current price: {last.get('close', 0):.2f}"
        else:
            price_range = "No price data"
            current = "No current price"

        # Token analysis section — only injected when signal quality is MEDIUM or HIGH.
        # SILENT/LOW quality means the tokenizer has nothing statistically useful to say,
        # so we don't pollute the LLM's context with noise.
        token_section = ""
        if token_analysis is not None and token_analysis.signal_quality in ("MEDIUM", "HIGH"):
            t = token_analysis.transition
            names = token_analysis.token_names[-5:] if token_analysis.token_names else []
            quality_tag = f"[{token_analysis.signal_quality} CONFIDENCE]"
            token_lines = [
                "",
                f"=== TOKEN ANALYSIS {quality_tag} (K-Means OHLC — statistical, not LLM-generated) ===",
                f"Recent candle tokens: {' -> '.join(names)}",
                f"Transition probability ({t.sequence_key}, n={t.sample_size}): "
                f"Bullish {t.bullish_prob:.0%} | Bearish {t.bearish_prob:.0%} | Neutral {t.neutral_prob:.0%}",
                f"Statistical bias: {t.dominant_direction} (confidence: {t.confidence:.2f})",
            ]
            if token_analysis.pattern_match:
                token_lines.append(f"Detected multi-candle pattern: {token_analysis.pattern_match}")
            if token_analysis.streak and token_analysis.streak["length"] >= 2:
                s = token_analysis.streak
                token_lines.append(f"Streak: {s['length']} consecutive {s['direction']} candles ({s['strength']})")
            if token_analysis.momentum_context:
                token_lines.append(f"3-bar momentum: {token_analysis.momentum_context}")
            if token_analysis.regime_bias:
                r = token_analysis.regime_bias
                token_lines.append(
                    f"REGIME PREDICTION (5-bar horizon, validated at 57-62% HR): "
                    f"{r['interpretation']}"
                )
            if token_analysis.transformer_pred:
                tp = token_analysis.transformer_pred
                token_lines.append(
                    f"TRANSFORMER PREDICTION (64-token context, deep pattern recognition): "
                    f"{tp['direction']} (bull={tp['bullish_prob']:.0%}, bear={tp['bearish_prob']:.0%}, "
                    f"confidence={tp['confidence']:.2f})"
                )
            token_lines.append(
                "NOTE: The regime prediction (5-bar) and transformer prediction use different methods. "
                "When they AGREE, conviction is high. Use to ANCHOR your trend assessment."
            )
            token_section = "\n".join(token_lines)

        return f"""Analyze the chart for {ticker}.

{price_range}
{current}

=== OHLCV DATA (last {len(bars)} bars) ===
{bars_text}

=== INDICATORS ===
{indicators_text}
{token_section}

Identify ALL chart patterns you see (most charts have 2-4 at different scales), precise support/resistance levels, trend, and trade setup.
Respond with the JSON object."""

    def _parse_response(
        self,
        ticker: str,
        raw: str,
        elapsed: float,
    ) -> ChartAnalysis:
        """Parse LLM response into ChartAnalysis. JSON first, regex fallback."""
        # Check for LLM errors
        if raw.startswith("[ERROR:"):
            return ChartAnalysis(
                ticker=ticker,
                patterns=[],
                support_levels=[],
                resistance_levels=[],
                trend="SIDEWAYS",
                trend_strength="WEAK",
                key_observation="Analysis failed",
                trade_setup="No setup — LLM error",
                risk_level="HIGH",
                generation_time=elapsed,
                error=raw,
            )

        # Try JSON parsing first
        parsed = self._try_json_parse(raw)
        if parsed:
            return ChartAnalysis(
                ticker=ticker,
                patterns=parsed.get("patterns", []),
                support_levels=[float(x) for x in parsed.get("support_levels", [])],
                resistance_levels=[float(x) for x in parsed.get("resistance_levels", [])],
                trend=parsed.get("trend", "SIDEWAYS").upper(),
                trend_strength=parsed.get("trend_strength", "MODERATE").upper(),
                key_observation=parsed.get("key_observation", "No observation"),
                trade_setup=parsed.get("trade_setup", "No clear setup"),
                risk_level=parsed.get("risk_level", "MEDIUM").upper(),
                generation_time=elapsed,
            )

        # Fallback: regex extraction from freeform text
        return self._regex_fallback(ticker, raw, elapsed)

    def _try_json_parse(self, raw: str) -> Optional[dict]:
        """Attempt to extract and parse JSON from LLM response."""
        text = raw.strip()

        # Strip markdown code fences if present
        if text.startswith("```"):
            # Remove opening fence (```json or ```)
            text = re.sub(r"^```(?:json)?\s*\n?", "", text)
            # Remove closing fence
            text = re.sub(r"\n?```\s*$", "", text)

        # Try direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try to find a JSON object in the text
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        return None

    def _regex_fallback(
        self,
        ticker: str,
        raw: str,
        elapsed: float,
    ) -> ChartAnalysis:
        """Extract what we can from freeform text when JSON parsing fails."""
        upper = raw.upper()

        # Trend detection
        trend = "SIDEWAYS"
        if "BREAKOUT" in upper:
            trend = "BREAKOUT"
        elif "BREAKDOWN" in upper:
            trend = "BREAKDOWN"
        elif "UPTREND" in upper or "BULLISH" in upper:
            trend = "UPTREND"
        elif "DOWNTREND" in upper or "BEARISH" in upper:
            trend = "DOWNTREND"

        # Trend strength
        trend_strength = "MODERATE"
        if "STRONG" in upper:
            trend_strength = "STRONG"
        elif "WEAK" in upper:
            trend_strength = "WEAK"

        # Risk level
        risk_level = "MEDIUM"
        if "HIGH RISK" in upper or "HIGH-RISK" in upper:
            risk_level = "HIGH"
        elif "LOW RISK" in upper or "LOW-RISK" in upper:
            risk_level = "LOW"

        # Extract price levels (numbers that look like stock prices)
        price_numbers = re.findall(r"\$?([\d]{1,5}\.[\d]{1,2})", raw)
        prices = [float(p) for p in price_numbers]

        # Split prices into support/resistance heuristically:
        # mentions near "support" go to support, near "resistance" go to resistance
        support_levels = []
        resistance_levels = []
        for match in re.finditer(r"(support|resistance)[^\d]*\$?([\d]{1,5}\.[\d]{1,2})", raw, re.IGNORECASE):
            level_type = match.group(1).lower()
            price = float(match.group(2))
            if level_type == "support":
                support_levels.append(price)
            else:
                resistance_levels.append(price)

        # Deduplicate + nearest-first vs last mentioned prices as weak anchor
        try:
            from src.analysis.toolkit import normalize_sr_levels

            anchor = prices[-1] if prices else None
            support_levels, resistance_levels = normalize_sr_levels(
                support_levels, resistance_levels, anchor, n_levels=3
            )
        except Exception:
            support_levels = sorted(set(support_levels), reverse=True)
            resistance_levels = sorted(set(resistance_levels))

        # Pattern names detection
        pattern_names = {
            "head and shoulders": "REVERSAL",
            "inverse head and shoulders": "REVERSAL",
            "double top": "REVERSAL",
            "double bottom": "REVERSAL",
            "triple top": "REVERSAL",
            "triple bottom": "REVERSAL",
            "ascending triangle": "CONTINUATION",
            "descending triangle": "CONTINUATION",
            "symmetric triangle": "BILATERAL",
            "rising wedge": "REVERSAL",
            "falling wedge": "REVERSAL",
            "bull flag": "CONTINUATION",
            "bear flag": "CONTINUATION",
            "pennant": "CONTINUATION",
            "cup and handle": "CONTINUATION",
            "rounding top": "REVERSAL",
            "rounding bottom": "REVERSAL",
        }

        patterns = []
        for pname, ptype in pattern_names.items():
            if pname.lower() in raw.lower():
                patterns.append({
                    "name": pname.title(),
                    "type": ptype,
                    "confidence": 0.5,  # unknown from freeform text
                    "description": f"Detected mention of {pname} in analysis",
                    "price_levels": {},
                })

        # Key observation: first sentence of the response
        first_sentence = raw.split(".")[0].strip() if raw else "No observation"
        if len(first_sentence) > 200:
            first_sentence = first_sentence[:200] + "..."

        return ChartAnalysis(
            ticker=ticker,
            patterns=patterns,
            support_levels=support_levels,
            resistance_levels=resistance_levels,
            trend=trend,
            trend_strength=trend_strength,
            key_observation=first_sentence,
            trade_setup=raw[:300] if raw else "No setup available",
            risk_level=risk_level,
            generation_time=elapsed,
            error="JSON parse failed — used regex fallback",
        )


# ── Standalone Quick Read ───────────────────────────────────────────

def _find_swing_levels(
    prices: list[float],
    current: float,
    window: int = 5,
    band_pct: float = 35.0,
) -> dict:
    """Partition swing highs/lows by their position relative to current price.

    Returns a dict with four lists (each rounded, deduped, capped at 3):
      - resistance: swing highs strictly ABOVE current (closest above first)
      - support: swing lows strictly BELOW current (closest below first)
      - flipped: swing highs BELOW current — broken resistance, often acts as support
      - broken_support: swing lows ABOVE current — gapped-through support, rare

    The split-by-current-price design exists because the LLM was citing swing
    highs as "resistance" even when they sat below price (impossible) and
    inventing breakouts above unbroken levels. Pre-classifying removes the
    ambiguity from the prompt.

    ``band_pct`` clips levels to within ±N% of current (default 35%, same
    local band as toolkit rank_levels_nearest). Without this clip, a 5-year
    monthly chart cites swing lows from 2020 as "support" even after the stock
    has 4x'd. Pass 0 (or None) to disable.
    """
    if len(prices) < window + 2:
        return {"resistance": [], "support": [], "flipped": [], "broken_support": []}

    swing_highs, swing_lows = [], []
    for i in range(window, len(prices) - 1):
        chunk = prices[i - window:i + 1]
        if prices[i] == max(chunk):
            swing_highs.append(prices[i])
        if prices[i] == min(chunk):
            swing_lows.append(prices[i])

    swing_highs = sorted({round(h, 2) for h in swing_highs})
    swing_lows = sorted({round(l, 2) for l in swing_lows})

    if band_pct and band_pct > 0 and current > 0:
        lo = current * (1 - band_pct / 100.0)
        hi = current * (1 + band_pct / 100.0)
        swing_highs = [h for h in swing_highs if lo <= h <= hi]
        swing_lows = [l for l in swing_lows if lo <= l <= hi]

    return {
        "resistance": sorted(h for h in swing_highs if h > current)[:3],
        "support": sorted((l for l in swing_lows if l < current), reverse=True)[:3],
        "flipped": sorted((h for h in swing_highs if h < current), reverse=True)[:3],
        "broken_support": sorted(l for l in swing_lows if l > current)[:3],
    }


# Skip "former resistance now support" / "resistance flipped" — ambiguous phrasing.
_KEYWORD_RE = re.compile(
    r"\b(resistance|support)\b(?!\s+(?:turned|flipped|now|acting|became))",
    re.IGNORECASE,
)
# Require a decimal — sidesteps RSI/ADX/integer-percentage false positives.
_PRICE_RE = re.compile(r"\$?(\d{1,5}\.\d{1,2})\b")


def _validate_cited_levels(text: str, current_price: float, tolerance_pct: float = 0.5) -> list[str]:
    """Scan an LLM narrative for cited support/resistance levels and return
    the ones on the wrong side of the current price.

    A "resistance" must sit above current price; a "support" below. We allow
    a small tolerance (0.5% by default) so a level cited at exactly the close
    doesn't false-flag.

    Strategy: find each "support"/"resistance" keyword, then scan the next
    ~100 chars (capped at the next keyword or sentence end) for decimal price
    numbers. This catches comma/and-coordinated lists like "resistance at
    39.13 and 41.46" that a single regex would miss.

    Returns deduped list of human-readable violation strings. Empty = clean.
    Heuristic, not exhaustive — accepts some false negatives over false
    positives.
    """
    if not text or current_price <= 0:
        return []

    tol = current_price * (tolerance_pct / 100.0)
    violations: list[str] = []
    seen: set[str] = set()

    keywords = list(_KEYWORD_RE.finditer(text))
    for i, kw in enumerate(keywords):
        kind = kw.group(1).lower()
        start = kw.end()
        next_kw = keywords[i + 1].start() if i + 1 < len(keywords) else len(text)
        # Find a sentence-ending period (followed by whitespace or EOS).
        # Plain ``find('.')`` matches the decimal point inside prices like
        # "64.84" and slices the window before the number.
        sentence_end = len(text)
        for m in re.finditer(r"\.(?=\s|$)", text[start:]):
            sentence_end = start + m.start()
            break
        end = min(start + 120, next_kw, sentence_end + 1)
        window = text[start:end]

        for num_match in _PRICE_RE.finditer(window):
            try:
                level = float(num_match.group(1))
            except ValueError:
                continue
            # Sanity bounds: prices within 0.05x-20x current
            if level < current_price * 0.05 or level > current_price * 20:
                continue
            if kind == "resistance" and level < current_price - tol:
                key = f"resistance {level:.2f}"
                if key not in seen:
                    seen.add(key)
                    violations.append(f"{key} is below price {current_price:.2f}")
            elif kind == "support" and level > current_price + tol:
                key = f"support {level:.2f}"
                if key not in seen:
                    seen.add(key)
                    violations.append(f"{key} is above price {current_price:.2f}")
    return violations


async def quick_chart_read(
    ticker: str,
    prices: list[float],
    volumes: list[float] = None,
    indicators: dict | None = None,
) -> str:
    """
    Fast one-paragraph chart read for Discord !chart command.

    Takes raw price/volume lists instead of full OHLCV dicts — designed
    for quick calls where you just have closing prices.

    Args:
        ticker: Stock symbol
        prices: List of closing prices (oldest first)
        volumes: Optional list of volumes (same length as prices)
        indicators: Optional precomputed indicator dict (keys: rsi, macd,
            bollinger, adx, summary). When supplied, the LLM sees the same
            indicator readings the embed displays — prevents narrative/embed
            contradictions like "downtrend" next to "TA: BULLISH".

    Returns:
        One-paragraph chart read string.
    """
    ticker = ticker.upper().strip()

    if not prices or len(prices) < 2:
        return f"{ticker}: Not enough price data for analysis."

    # Compute basic stats for context
    current = prices[-1]
    prev = prices[-2]
    change_pct = ((current - prev) / prev) * 100
    high = max(prices)
    low = min(prices)

    # Simple trend: compare first third avg vs last third avg
    third = max(len(prices) // 3, 1)
    early_avg = sum(prices[:third]) / third
    late_avg = sum(prices[-third:]) / third
    trend = "up" if late_avg > early_avg * 1.01 else "down" if late_avg < early_avg * 0.99 else "flat"

    # Pre-classify swing levels by position vs current price.
    levels = _find_swing_levels(prices, current)

    # Build compact data summary
    lines = [f"Ticker: {ticker}"]
    lines.append(f"Current: {current:.2f} ({change_pct:+.1f}% last bar)")
    lines.append(f"Range ({len(prices)} bars): {low:.2f} - {high:.2f}")
    lines.append(f"Overall trend: {trend}")

    if levels["resistance"]:
        lines.append(
            f"Active resistance (ABOVE {current:.2f}): "
            f"{', '.join(f'{r:.2f}' for r in levels['resistance'])}"
        )
    else:
        lines.append(f"Active resistance (ABOVE {current:.2f}): NONE — price at recent highs")
    if levels["support"]:
        lines.append(
            f"Active support (BELOW {current:.2f}): "
            f"{', '.join(f'{s:.2f}' for s in levels['support'])}"
        )
    else:
        lines.append(f"Active support (BELOW {current:.2f}): NONE — price at recent lows")
    if levels["flipped"]:
        lines.append(
            f"Former resistance now flipped to support (BELOW {current:.2f}): "
            f"{', '.join(f'{f:.2f}' for f in levels['flipped'])}"
        )
    if levels["broken_support"]:
        lines.append(
            f"Broken support (price gapped below, levels now ABOVE {current:.2f}): "
            f"{', '.join(f'{b:.2f}' for b in levels['broken_support'])}"
        )

    # Price vs key MAs
    if len(prices) >= 20:
        sma20 = sum(prices[-20:]) / 20
        lines.append(f"vs SMA20: {((current/sma20)-1)*100:+.1f}% ({'BELOW' if current < sma20 else 'ABOVE'})")
    if len(prices) >= 50:
        sma50 = sum(prices[-50:]) / 50
        lines.append(f"vs SMA50: {((current/sma50)-1)*100:+.1f}% ({'BELOW' if current < sma50 else 'ABOVE'})")

    # Last 20 prices for detail
    recent = prices[-20:] if len(prices) > 20 else prices
    lines.append(f"Recent prices: {', '.join(f'{p:.2f}' for p in recent)}")

    if volumes:
        recent_vol = volumes[-20:] if len(volumes) > 20 else volumes
        avg_vol = sum(recent_vol) / len(recent_vol) if recent_vol else 0
        last_vol = recent_vol[-1] if recent_vol else 0
        vol_ratio = last_vol / avg_vol if avg_vol > 0 else 1.0
        lines.append(f"Volume: last={last_vol:,.0f}, avg={avg_vol:,.0f}, ratio={vol_ratio:.1f}x")

        # Volume trend (are recent volumes rising or falling?)
        if len(volumes) >= 10:
            early_vol_avg = sum(volumes[-20:-10]) / 10 if len(volumes) >= 20 else sum(volumes[:len(volumes)//2]) / max(len(volumes)//2, 1)
            late_vol_avg = sum(volumes[-10:]) / 10
            vol_trend = "RISING" if late_vol_avg > early_vol_avg * 1.15 else "FALLING" if late_vol_avg < early_vol_avg * 0.85 else "STEADY"
            lines.append(f"Volume trend: {vol_trend}")

        # Climax detection (extremely high volume bar = potential exhaustion)
        if vol_ratio > 3.0:
            lines.append(f"VOLUME CLIMAX: {vol_ratio:.1f}x avg — potential exhaustion/capitulation")
        elif vol_ratio > 2.0:
            lines.append(f"High volume: {vol_ratio:.1f}x avg — institutional activity likely")
        elif vol_ratio < 0.5:
            lines.append(f"Low volume: {vol_ratio:.1f}x avg — lack of conviction, move may not hold")

    # Precomputed indicator readings — must match what the embed displays.
    # Without this block the narrative LLM produced "downtrend" verdicts that
    # contradicted the BULLISH TA consensus shown right next to it.
    if indicators:
        rsi = indicators.get("rsi", {}) if isinstance(indicators.get("rsi"), dict) else {}
        rsi_val = rsi.get("value")
        rsi_sig = rsi.get("signal", "")
        if rsi_val is not None:
            lines.append(f"RSI(14): {rsi_val:.0f} ({rsi_sig})")

        macd = indicators.get("macd", {}) if isinstance(indicators.get("macd"), dict) else {}
        macd_state = macd.get("state", "")
        macd_cross = macd.get("crossover", "")
        if macd_state or macd_cross:
            cross_note = f" — {macd_cross}" if macd_cross and macd_cross not in ("NONE", "NO_DATA") else ""
            lines.append(f"MACD: {macd_state}{cross_note}".strip())

        boll = indicators.get("bollinger", {}) if isinstance(indicators.get("bollinger"), dict) else {}
        bb_sig = boll.get("signal", "")
        if bb_sig:
            lines.append(f"Bollinger: {bb_sig}")

        adx = indicators.get("adx", {}) if isinstance(indicators.get("adx"), dict) else {}
        adx_val = adx.get("value")
        adx_dir = adx.get("direction", "")
        if adx_val is not None:
            lines.append(f"ADX: {adx_val:.0f} ({adx_dir})")

        consensus = indicators.get("summary", {}).get("consensus") if isinstance(indicators.get("summary"), dict) else None
        if consensus:
            lines.append(f"TA Consensus: {consensus} (your trend assessment must agree or explicitly reconcile)")

    # Short interest data (if available)
    try:
        from src.feeds.short_interest import get_short_data
        short = get_short_data(ticker)
        if short and short.get("signal") != "NO_DATA":
            si_pct = short.get("short_pct_float", 0)
            si_ratio = short.get("short_ratio", 0)
            si_signal = short.get("signal", "")
            lines.append(f"Short interest: {si_pct:.1%} of float, {si_ratio:.1f} days to cover ({si_signal})")
            if si_signal in ("SQUEEZE_RISK", "EXTREME"):
                lines.append(f"SHORT SQUEEZE RISK: {si_pct:.0%} short float — any bounce could trigger covering")
    except Exception:
        pass

    data_text = "\n".join(lines)

    llm = _get_chart_llm(timeout=45.0)

    try:
        result = await llm.chat(
            system_prompt=QUICK_READ_SYSTEM_PROMPT,
            user_prompt=f"Quick chart read:\n\n{data_text}",
            temperature=0.4,
            max_tokens=256,
        )
    except Exception as e:
        result = f"{ticker} @ {current:.2f}: Unable to generate chart read ({e})"

    if result.startswith("[ERROR:"):
        return f"{ticker} @ {current:.2f}: Chart read unavailable — LLM error."

    return result


# ── Multi-Timeframe Analysis ──────────────────────────────────────────

TIMEFRAMES = {
    "daily": {"period": "3mo", "interval": "1d", "label": "Daily (3 months)"},
    "weekly": {"period": "1y", "interval": "1wk", "label": "Weekly (1 year)"},
    "monthly": {"period": "5y", "interval": "1mo", "label": "Monthly (5 years)"},
    "4h": {"period": "1mo", "interval": "1h", "label": "4-Hour (1 month)"},  # yfinance gives 1h, we'll downsample
}

MTF_SYNTHESIS_PROMPT = """You are a senior technical strategist synthesizing chart analysis across multiple timeframes.

You have chart reads from different timeframes for the same stock. Your job:

1. Identify ALIGNMENT: are all timeframes pointing the same direction? Alignment = high conviction.
2. Identify DIVERGENCE: if the daily is bearish but weekly is bullish, that's a pullback in an uptrend — NOT a reversal.
3. Determine the DOMINANT timeframe: for swing trades (1-2 weeks), the weekly trend dominates. For day trades, the 4h/daily dominate.
4. Give a FINAL VERDICT that accounts for all timeframes.

HARD RULES — violations make the output invalid:
- Every "resistance" level you cite MUST be ABOVE the current price stated in the prompt header.
- Every "support" level you cite MUST be BELOW the current price stated in the prompt header.
- Stop-loss MUST be within 10% of entry on swing setups (or explicitly justified if wider — e.g. "wide stop because monthly support is at X").
- Entry, target, and stop must be specific prices that appear in the per-timeframe data — do not invent round numbers.
- If the timeframes contradict, say so plainly. Do not paper over divergence with "buy here with caution".
- If a per-timeframe TA consensus disagrees with the narrative trend, call it out explicitly.
- If a timeframe's data is unavailable or incomplete, state that explicitly rather than estimating or omitting it — e.g. "Weekly data unavailable — synthesis based on daily and monthly only."

Rules:
- Monthly trend is the "tide" — don't fight it
- Weekly trend is the "wave" — this is your primary direction
- Daily trend is the "ripple" — this is your entry timing
- 4H is the "splash" — fine-tune entries and stops
- If weekly and monthly AGREE but daily DISAGREES, it's a pullback = buying opportunity (in uptrend) or dead cat bounce (in downtrend)
- If ALL timeframes agree, say so explicitly — this is rare and powerful

CONVICTION calibration: HIGH = all major timeframes aligned, LOW = only one timeframe supports the view. Do not default to MEDIUM when the timeframes clearly agree or disagree.

Format your response as:
ALIGNMENT: [ALIGNED/PARTIAL/DIVERGENT]
DOMINANT TREND: [BULLISH/BEARISH/NEUTRAL]
CONVICTION: [HIGH/MEDIUM/LOW]

Then a 2-3 paragraph synthesis explaining:
- What each timeframe shows
- Where they agree and disagree
- What a trader should do right now
- Key levels to watch (each labelled support or resistance, on the correct side of current price)

Keep it under 300 words. Be specific with price levels.
Respond with ONLY the labeled format above — no preamble, no explanation outside the structure.
CRITICAL: Plain text only. No bold (**), no italic (*), no headers (#), no horizontal rules (---). Raw text only."""


@dataclass
class MultiTimeframeAnalysis:
    """Results from analyzing multiple timeframes."""
    ticker: str
    timeframe_reads: dict[str, str]  # {"daily": "...", "weekly": "...", ...}
    timeframe_indicators: dict[str, dict]  # {"daily": {rsi: ..., macd: ...}, ...}
    synthesis: str
    alignment: str  # ALIGNED, PARTIAL, DIVERGENT
    dominant_trend: str  # BULLISH, BEARISH, NEUTRAL
    conviction: str  # HIGH, MEDIUM, LOW
    generation_time: float


async def multi_timeframe_chart(
    ticker: str,
    timeframes: list[str] | None = None,
    llm_api_key: str = "",
    llm_base_url: str = "http://localhost:11434/v1",
    llm_model: str = "",
) -> MultiTimeframeAnalysis:
    """Run chart analysis across multiple timeframes and synthesize.

    Args:
        ticker: Stock symbol
        timeframes: Which timeframes to analyze. Default: ["daily", "weekly", "monthly"]
        llm_*: LLM configuration (defaults to local Ollama)

    Returns:
        MultiTimeframeAnalysis with per-timeframe reads + synthesis
    """
    import asyncio

    start = time.time()
    ticker = ticker.upper().strip()
    if timeframes is None:
        timeframes = ["daily", "weekly", "monthly"]

    # Fetch data for all timeframes
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker)
    except Exception as e:
        return MultiTimeframeAnalysis(
            ticker=ticker, timeframe_reads={}, timeframe_indicators={},
            synthesis=f"Failed to fetch data: {e}",
            alignment="UNKNOWN", dominant_trend="UNKNOWN", conviction="LOW",
            generation_time=time.time() - start,
        )

    # Fetch all timeframe data in parallel (yfinance is sync, so we thread them)
    loop = asyncio.get_event_loop()
    tf_data = {}

    for tf_name in timeframes:
        tf_config = TIMEFRAMES.get(tf_name)
        if not tf_config:
            continue
        try:
            hist = await loop.run_in_executor(
                None,
                lambda p=tf_config["period"], i=tf_config["interval"]: stock.history(period=p, interval=i)
            )
            if not hist.empty:
                tf_data[tf_name] = {
                    "closes": hist["Close"].tolist(),
                    "highs": hist["High"].tolist(),
                    "lows": hist["Low"].tolist(),
                    "opens": hist["Open"].tolist(),
                    "volumes": hist["Volume"].tolist(),
                    "label": tf_config["label"],
                }
        except Exception:
            pass

    if not tf_data:
        return MultiTimeframeAnalysis(
            ticker=ticker, timeframe_reads={}, timeframe_indicators={},
            synthesis=f"No data available for {ticker}",
            alignment="UNKNOWN", dominant_trend="UNKNOWN", conviction="LOW",
            generation_time=time.time() - start,
        )

    # Compute indicators for each timeframe
    from src.models.technical_indicators import compute_indicators

    tf_indicators = {}
    for tf_name, data in tf_data.items():
        tf_indicators[tf_name] = compute_indicators(
            closes=data["closes"],
            highs=data["highs"],
            lows=data["lows"],
            volumes=data["volumes"],
        )

    # Generate chart reads for each timeframe in parallel.
    # Pass the precomputed indicator dict into quick_chart_read so the
    # narrative LLM sees the same RSI/MACD/ADX/consensus as the embed.
    async def _read_timeframe(tf_name: str) -> tuple[str, str]:
        data = tf_data[tf_name]
        label = data["label"]
        ind = tf_indicators.get(tf_name, {})
        prices = data["closes"]
        reading = await quick_chart_read(ticker, prices, data.get("volumes"), indicators=ind)
        return tf_name, f"**{label}**\n{reading}"

    tasks = [_read_timeframe(tf) for tf in tf_data.keys()]
    results = await asyncio.gather(*tasks)
    tf_reads = {name: text for name, text in results}

    # Synthesize across timeframes.
    # If a caller explicitly passed an LLM config, honor it (back-compat for
    # callers that want a specific Ollama endpoint or model). Otherwise use
    # the auto-selected client (Anthropic if key present, Ollama otherwise).
    if llm_api_key or llm_model or llm_base_url != "http://localhost:11434/v1":
        llm = AsyncLLMClient(
            api_key=llm_api_key,
            base_url=llm_base_url,
            model=llm_model or "qwen2.5:7b",
            timeout=60.0,
        )
    else:
        llm = _get_chart_llm(timeout=60.0)

    reads_text = "\n\n".join(
        f"{'='*40}\n{tf_reads[tf]}\n{'='*40}"
        for tf in timeframes if tf in tf_reads
    )

    # Anchor the synthesis with the current price + deterministic level lists
    # so the LLM physically cannot cite resistance below price or support above
    # price without contradicting the prompt header.
    ref_tf = "daily" if "daily" in tf_data else next(iter(tf_data))
    current_price = tf_data[ref_tf]["closes"][-1]
    daily_levels = _find_swing_levels(tf_data[ref_tf]["closes"], current_price)
    res_str = ", ".join(f"{r:.2f}" for r in daily_levels["resistance"]) or "none above current"
    sup_str = ", ".join(f"{s:.2f}" for s in daily_levels["support"]) or "none below current"

    synthesis = await llm.chat(
        system_prompt=MTF_SYNTHESIS_PROMPT,
        user_prompt=(
            f"Multi-timeframe chart analysis for {ticker} @ ${current_price:.2f} (daily close).\n\n"
            f"Deterministic levels from the daily chart (use these — do not invent others):\n"
            f"  Active resistance (ABOVE {current_price:.2f}): {res_str}\n"
            f"  Active support (BELOW {current_price:.2f}): {sup_str}\n\n"
            f"{reads_text}\n\n"
            f"Synthesize now. Reminder: cited resistance must be > {current_price:.2f}, "
            f"cited support must be < {current_price:.2f}. Stop-loss within 10% of entry."
        ),
        temperature=0.3,
        max_tokens=600,
    )

    # Validate cited levels and append a sanity-check footer.
    # We don't regenerate on violation — just surface the mismatch so the user
    # can see the LLM disagreed with the data.
    violations = _validate_cited_levels(synthesis, current_price)
    backend_tag = f"{getattr(llm, 'backend', 'ollama')}/{getattr(llm, 'model', '?')}"
    footer_lines = [
        "",
        "—",
        f"**Data check** (deterministic, not LLM):",
        f"Current: ${current_price:.2f}  •  Resistance above: {res_str}  •  Support below: {sup_str}",
        f"Narrative model: `{backend_tag}`",
    ]
    if violations:
        footer_lines.append(f"⚠️ Narrative cited {len(violations)} level(s) on the wrong side of price: {', '.join(violations)}")
    synthesis = synthesis.rstrip() + "\n" + "\n".join(footer_lines)

    # Parse alignment/trend/conviction from synthesis
    alignment = "PARTIAL"
    dominant_trend = "NEUTRAL"
    conviction = "MEDIUM"

    for line in synthesis.split("\n"):
        upper = line.strip().upper()
        if upper.startswith("ALIGNMENT:"):
            val = upper.split(":", 1)[1].strip()
            if "ALIGNED" in val and "PARTIAL" not in val and "DIVERGENT" not in val:
                alignment = "ALIGNED"
            elif "DIVERGENT" in val:
                alignment = "DIVERGENT"
            else:
                alignment = "PARTIAL"
        elif upper.startswith("DOMINANT TREND:"):
            val = upper.split(":", 1)[1].strip()
            if "BULL" in val:
                dominant_trend = "BULLISH"
            elif "BEAR" in val:
                dominant_trend = "BEARISH"
        elif upper.startswith("CONVICTION:"):
            val = upper.split(":", 1)[1].strip()
            if "HIGH" in val:
                conviction = "HIGH"
            elif "LOW" in val:
                conviction = "LOW"

    return MultiTimeframeAnalysis(
        ticker=ticker,
        timeframe_reads=tf_reads,
        timeframe_indicators=tf_indicators,
        synthesis=synthesis,
        alignment=alignment,
        dominant_trend=dominant_trend,
        conviction=conviction,
        generation_time=time.time() - start,
    )
