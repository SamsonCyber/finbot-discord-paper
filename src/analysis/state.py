"""
Structured Analysis State — typed global state for multi-agent analysis.

Instead of passing free-text reports between agents, each agent writes
structured output to a GlobalAnalysisState. The CIO synthesis reads
typed fields (verdict, conviction, key levels) rather than parsing prose.

This reduces information loss during synthesis and makes agent outputs
machine-queryable for downstream consumers (consensus engine, risk
manager, portfolio backtester).

The raw narrative is preserved in each report for Discord/UI display.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional


class Verdict(str, Enum):
    STRONG_BUY = "STRONG_BUY"
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"
    STRONG_SELL = "STRONG_SELL"

    @classmethod
    def from_str(cls, s: str) -> "Verdict":
        s = s.upper().replace(" ", "_").strip()
        # Handle persona-specific verdict strings
        aliases = {
            "WOULD_BUY": cls.BUY,
            "HIGH_CONVICTION_BUY": cls.STRONG_BUY,
            "SPECULATIVE_BUY": cls.BUY,
            "ALLOCATE": cls.BUY,
            "LONG": cls.BUY,
            "PASS": cls.HOLD,
            "FLAT": cls.HOLD,
            "WATCHLIST": cls.HOLD,
            "NO_EDGE": cls.HOLD,
            "WOULD_NOT_BUY": cls.SELL,
            "REDUCE": cls.SELL,
            "HEDGE": cls.SELL,
            "AVOID": cls.SELL,
            "SHORT": cls.SELL,
        }
        if s in aliases:
            return aliases[s]
        try:
            return cls(s)
        except ValueError:
            if "BUY" in s:
                return cls.BUY
            if "SELL" in s or "SHORT" in s:
                return cls.SELL
            return cls.HOLD


@dataclass
class KeyLevels:
    """Price levels that define the trade thesis."""
    support: Optional[float] = None
    resistance: Optional[float] = None
    entry: Optional[float] = None
    target: Optional[float] = None
    stop_loss: Optional[float] = None
    invalidation: Optional[float] = None  # price that kills the thesis

    def to_dict(self) -> dict:
        return {k: v for k, v in {
            "support": self.support,
            "resistance": self.resistance,
            "entry": self.entry,
            "target": self.target,
            "stop_loss": self.stop_loss,
            "invalidation": self.invalidation,
        }.items() if v is not None}


@dataclass
class StructuredReport:
    """Typed output from a single analyst or persona.

    Produced by asking the LLM to return JSON alongside its narrative.
    The narrative is preserved for display; the structured fields are
    used by the synthesis engine.
    """
    domain: str                          # 'technical', 'fundamental', 'flow', 'macro', or persona name
    verdict: Verdict = Verdict.HOLD
    conviction: float = 0.5              # 0.0 (no conviction) to 1.0 (max conviction)
    key_levels: KeyLevels = field(default_factory=KeyLevels)
    invalidation: str = ""               # text description of what flips the thesis
    evidence: List[str] = field(default_factory=list)  # top supporting data points
    risks: List[str] = field(default_factory=list)     # key risks identified
    narrative: str = ""                  # full free-text report (for display)

    def to_dict(self) -> dict:
        return {
            "domain": self.domain,
            "verdict": self.verdict.value,
            "conviction": self.conviction,
            "key_levels": self.key_levels.to_dict(),
            "invalidation": self.invalidation,
            "evidence": self.evidence,
            "risks": self.risks,
        }

    @classmethod
    def from_json(cls, data: dict, domain: str, narrative: str = "") -> "StructuredReport":
        """Parse a structured report from LLM JSON output.

        Tolerant of missing fields and non-standard values.
        """
        verdict_str = data.get("verdict", "HOLD")
        verdict = Verdict.from_str(str(verdict_str))

        # Parse conviction: accept 0-100 or 0.0-1.0
        raw_conviction = data.get("conviction", 50)
        try:
            conviction = float(raw_conviction)
            if conviction > 1.0:
                conviction = conviction / 100.0
            conviction = max(0.0, min(1.0, conviction))
        except (ValueError, TypeError):
            conviction = 0.5

        # Parse key levels
        levels_data = data.get("key_levels", {})
        if not isinstance(levels_data, dict):
            levels_data = {}

        def _parse_price(v):
            if v is None:
                return None
            try:
                val = float(str(v).replace("$", "").replace(",", ""))
                return val if val > 0 else None
            except (ValueError, TypeError):
                return None

        key_levels = KeyLevels(
            support=_parse_price(levels_data.get("support")),
            resistance=_parse_price(levels_data.get("resistance")),
            entry=_parse_price(levels_data.get("entry")),
            target=_parse_price(levels_data.get("target")),
            stop_loss=_parse_price(levels_data.get("stop_loss")),
            invalidation=_parse_price(levels_data.get("invalidation_price")),
        )

        # Parse lists (tolerate strings)
        evidence = data.get("evidence", [])
        if isinstance(evidence, str):
            evidence = [evidence]

        risks = data.get("risks", [])
        if isinstance(risks, str):
            risks = [risks]

        return cls(
            domain=domain,
            verdict=verdict,
            conviction=conviction,
            key_levels=key_levels,
            invalidation=str(data.get("invalidation", "")),
            evidence=evidence[:5],
            risks=risks[:5],
            narrative=narrative,
        )


@dataclass
class GlobalAnalysisState:
    """Typed global state that all agents read from and write to.

    The synthesis engine reads structured fields instead of parsing prose.
    """
    ticker: str
    timestamp: datetime = field(default_factory=datetime.now)
    current_price: Optional[float] = None

    # Structured reports from each analyst / persona
    reports: Dict[str, StructuredReport] = field(default_factory=dict)

    # Synthesis output
    consensus_verdict: Optional[Verdict] = None
    consensus_confidence: float = 0.0

    def add_report(self, role: str, report: StructuredReport):
        self.reports[role] = report

    def agreement_score(self) -> float:
        """How much do the analysts agree? 1.0 = unanimous, 0.0 = split."""
        if not self.reports:
            return 0.0

        verdicts = [r.verdict for r in self.reports.values()]
        # Map to numeric: BUY-family = +1, SELL-family = -1, HOLD = 0
        scores = []
        for v in verdicts:
            if v in (Verdict.BUY, Verdict.STRONG_BUY):
                scores.append(1.0)
            elif v in (Verdict.SELL, Verdict.STRONG_SELL):
                scores.append(-1.0)
            else:
                scores.append(0.0)

        if not scores:
            return 0.0

        mean = sum(scores) / len(scores)
        # Agreement = 1 - variance (normalized)
        variance = sum((s - mean) ** 2 for s in scores) / len(scores)
        return max(0.0, 1.0 - variance)

    def majority_direction(self) -> str:
        """Which direction do most analysts lean? Returns 'BULLISH', 'BEARISH', or 'MIXED'."""
        if not self.reports:
            return "MIXED"

        bull = sum(1 for r in self.reports.values() if r.verdict in (Verdict.BUY, Verdict.STRONG_BUY))
        bear = sum(1 for r in self.reports.values() if r.verdict in (Verdict.SELL, Verdict.STRONG_SELL))

        if bull > bear:
            return "BULLISH"
        elif bear > bull:
            return "BEARISH"
        return "MIXED"

    def structured_summary(self) -> str:
        """Generate a compact structured summary for the CIO synthesis prompt.

        This replaces the free-text concatenation of analyst reports.
        The CIO still gets the narratives, but NOW also gets a machine-readable
        overview that makes disagreements and conviction levels explicit.
        """
        lines = [f"=== STRUCTURED STATE for {self.ticker} @ ${self.current_price} ==="]
        lines.append(f"Agreement: {self.agreement_score():.0%} | Direction: {self.majority_direction()}")
        lines.append("")

        for role, r in self.reports.items():
            conv_pct = int(r.conviction * 100)
            levels_str = ", ".join(f"{k}=${v:.2f}" for k, v in r.key_levels.to_dict().items())
            lines.append(f"[{role.upper()}] {r.verdict.value} ({conv_pct}% conviction)")
            if levels_str:
                lines.append(f"  Levels: {levels_str}")
            if r.invalidation:
                lines.append(f"  Invalidation: {r.invalidation}")
            if r.evidence:
                lines.append(f"  Evidence: {'; '.join(r.evidence[:3])}")
            if r.risks:
                lines.append(f"  Risks: {'; '.join(r.risks[:2])}")
            lines.append("")

        return "\n".join(lines)
