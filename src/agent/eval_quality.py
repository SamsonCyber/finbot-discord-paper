"""Static quality checks for agent research replies.

No LLM. Used by scripts and tests to catch 52w mislabels, missing epistemic
tags, and un-flagged suspect fundamentals.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass
class QualityFinding:
    code: str
    severity: str  # fail | warn | info
    detail: str


@dataclass
class QualityReport:
    ok: bool
    findings: list[QualityFinding] = field(default_factory=list)
    score: float = 1.0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "score": self.score,
            "findings": [
                {"code": f.code, "severity": f.severity, "detail": f.detail} for f in self.findings
            ],
            "meta": self.meta,
        }


def _fails(findings: Sequence[QualityFinding]) -> list[QualityFinding]:
    return [f for f in findings if f.severity == "fail"]


def check_52w_mislabel(
    text: str,
    *,
    window_high: float | None = None,
    window_low: float | None = None,
    high_52w: float | None = None,
    low_52w: float | None = None,
) -> list[QualityFinding]:
    findings: list[QualityFinding] = []
    low = (text or "").lower()
    if not text:
        return [QualityFinding("empty_text", "fail", "empty reply")]

    if window_high is not None and high_52w is not None:
        if abs(float(window_high) - float(high_52w)) > 0.05:
            for m in re.finditer(r"52[\s\-]?w(?:eek)?[^\n.]{0,50}?(\d+\.\d+)", low):
                val = float(m.group(1))
                if abs(val - float(window_high)) < 0.05 and abs(val - float(high_52w)) > 0.05:
                    findings.append(
                        QualityFinding(
                            "52w_high_mislabel",
                            "fail",
                            f"cites {val} as 52w high (window_high={window_high})",
                        )
                    )
    if window_low is not None and low_52w is not None:
        if abs(float(window_low) - float(low_52w)) > 0.05:
            for m in re.finditer(r"52[\s\-]?w(?:eek)?[^\n.]{0,50}?low[^\n.]{0,20}?(\d+\.\d+)", low):
                val = float(m.group(1))
                if abs(val - float(window_low)) < 0.05 and abs(val - float(low_52w)) > 0.05:
                    findings.append(
                        QualityFinding(
                            "52w_low_mislabel",
                            "fail",
                            f"cites {val} as 52w low (window_low={window_low})",
                        )
                    )
            # invalidation "6.22 (52w low" - ignore honest "not 52w" disclaimers
            wl = f"{float(window_low):.2f}"
            for m in re.finditer(rf"{re.escape(wl)}([^\n]{{0,40}})52[\s\-]?w", low):
                between = m.group(1) or ""
                if re.search(r"\bnot\b|\bperiod\b|\bwindow\b", between):
                    continue
                if abs(float(window_low) - float(low_52w)) > 0.5:
                    findings.append(
                        QualityFinding(
                            "window_as_52w_context",
                            "fail",
                            f"{wl} labeled near 52w (true low_52w={low_52w})",
                        )
                    )
                    break
    return findings


def check_epistemic(text: str, *, require: bool = True) -> list[QualityFinding]:
    findings: list[QualityFinding] = []
    low = (text or "").lower()
    if not text or len(text) < 80:
        return findings
    has = any(t in low for t in ("verified", "probable", "inferred", "speculative", "unsure"))
    if require and not has:
        findings.append(
            QualityFinding(
                "missing_epistemic_tags",
                "warn",
                "no VERIFIED/PROBABLE/INFERRED language in longer reply",
            )
        )
    return findings


def check_suspect_funds(text: str, data_quality: str | None) -> list[QualityFinding]:
    findings: list[QualityFinding] = []
    if (data_quality or "").lower() != "suspect":
        return findings
    low = (text or "").lower()
    if not any(
        k in low for k in ("suspect", "probable", "data quality", "data_quality", "flag", "outlier")
    ):
        findings.append(
            QualityFinding(
                "suspect_funds_unflagged",
                "fail",
                "fundamentals data_quality=suspect but reply never flags it",
            )
        )
    return findings


def check_tools_used(
    tool_names: Sequence[str],
    *,
    expected_any: Sequence[str] | None = None,
) -> list[QualityFinding]:
    findings: list[QualityFinding] = []
    names = set(tool_names or [])
    if expected_any:
        if not any(e in names for e in expected_any):
            findings.append(
                QualityFinding(
                    "missing_expected_tools",
                    "warn",
                    f"expected one of {list(expected_any)}, got {sorted(names)}",
                )
            )
    return findings


def check_thesis_depth(text: str, *, min_chars: int = 400) -> list[QualityFinding]:
    findings: list[QualityFinding] = []
    if len(text or "") < min_chars:
        findings.append(
            QualityFinding(
                "thesis_too_short",
                "warn",
                f"reply {len(text or '')} chars < {min_chars}",
            )
        )
    return findings


def evaluate_reply(
    text: str,
    *,
    ohlcv: dict[str, Any] | None = None,
    funds: dict[str, Any] | None = None,
    tool_names: Sequence[str] | None = None,
    expected_tools_any: Sequence[str] | None = None,
    require_epistemic: bool = True,
    min_chars: int = 0,
) -> QualityReport:
    ohlcv = ohlcv or {}
    funds = funds or {}
    findings: list[QualityFinding] = []
    findings.extend(
        check_52w_mislabel(
            text,
            window_high=ohlcv.get("window_high"),
            window_low=ohlcv.get("window_low"),
            high_52w=ohlcv.get("high_52w"),
            low_52w=ohlcv.get("low_52w"),
        )
    )
    findings.extend(check_epistemic(text, require=require_epistemic and len(text or "") >= 200))
    findings.extend(check_suspect_funds(text, funds.get("data_quality")))
    findings.extend(check_tools_used(tool_names or [], expected_any=expected_tools_any))
    if min_chars:
        findings.extend(check_thesis_depth(text, min_chars=min_chars))

    fails = _fails(findings)
    warns = [f for f in findings if f.severity == "warn"]
    score = 1.0 - 0.35 * len(fails) - 0.1 * len(warns)
    score = max(0.0, min(1.0, score))
    return QualityReport(
        ok=not fails,
        findings=findings,
        score=round(score, 3),
        meta={
            "tool_names": list(tool_names or []),
            "char_len": len(text or ""),
        },
    )
