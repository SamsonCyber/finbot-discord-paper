"""Per-user thesis cards (structured research memory).

Stored in SQLite via SessionMemory.thesis_cards. Not prefs: these are
research state (levels, invalidation, open questions) the agent reloads
on follow-up chat.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from src.agent.safe_ticker import safe_ticker

STANCES = frozenset({"bull", "base", "bear", "neutral", "mixed"})
CONVICTIONS = frozenset({"low", "med", "high", ""})

_MAX_TEXT = 800
_MAX_LIST = 8
_MAX_CARDS_PROMPT = 6


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clip(s: Any, n: int = _MAX_TEXT) -> str:
    t = re.sub(r"\s+", " ", str(s or "")).strip()
    return t[:n]


def _float_list(raw: Any) -> list[float]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = re.split(r"[\s,;]+", raw.strip())
        out: list[float] = []
        for p in parts:
            if not p:
                continue
            try:
                out.append(round(float(p), 4))
            except ValueError:
                continue
        return out[:_MAX_LIST]
    if isinstance(raw, (list, tuple)):
        out = []
        for x in raw:
            try:
                out.append(round(float(x), 4))
            except (TypeError, ValueError):
                continue
        return out[:_MAX_LIST]
    return []


def _str_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = [p.strip() for p in re.split(r"[|\n;]+", raw) if p.strip()]
        return [_clip(p, 200) for p in parts[:_MAX_LIST]]
    if isinstance(raw, (list, tuple)):
        return [_clip(x, 200) for x in raw if str(x).strip()][:_MAX_LIST]
    return []


@dataclass
class ThesisCard:
    ticker: str
    one_liner: str = ""
    stance: str = "neutral"
    bull: str = ""
    base: str = ""
    bear: str = ""
    support: list[float] = field(default_factory=list)
    resistance: list[float] = field(default_factory=list)
    invalidation: str = ""
    targets: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    last_tools: list[str] = field(default_factory=list)
    data_notes: str = ""
    conviction: str = "med"
    as_of_price: float | None = None
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"), default=str)

    def summary_line(self) -> str:
        inv = self.invalidation or " - "
        price = f"@{self.as_of_price}" if self.as_of_price is not None else ""
        return (
            f"{self.ticker} {price} stance={self.stance} conv={self.conviction or 'n/a'} "
            f"inv={_clip(inv, 80)} | {_clip(self.one_liner or self.bull or self.base, 100)}"
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ThesisCard:
        t = safe_ticker(str(raw.get("ticker") or ""))
        if not t:
            raise ValueError("invalid ticker")
        stance = str(raw.get("stance") or "neutral").lower().strip()
        if stance not in STANCES:
            stance = "neutral"
        conv = str(raw.get("conviction") or "med").lower().strip()
        if conv not in CONVICTIONS:
            conv = "med"
        price = raw.get("as_of_price")
        try:
            as_of_price = float(price) if price is not None and str(price) != "" else None
        except (TypeError, ValueError):
            as_of_price = None
        return cls(
            ticker=t,
            one_liner=_clip(raw.get("one_liner")),
            stance=stance,
            bull=_clip(raw.get("bull")),
            base=_clip(raw.get("base")),
            bear=_clip(raw.get("bear")),
            support=_float_list(raw.get("support")),
            resistance=_float_list(raw.get("resistance")),
            invalidation=_clip(raw.get("invalidation")),
            targets=_str_list(raw.get("targets")),
            open_questions=_str_list(raw.get("open_questions")),
            last_tools=_str_list(raw.get("last_tools")),
            data_notes=_clip(raw.get("data_notes"), 400),
            conviction=conv,
            as_of_price=as_of_price,
            updated_at=_clip(raw.get("updated_at") or _now_iso(), 40),
        )

    def merge(self, patch: dict[str, Any]) -> ThesisCard:
        """Merge non-empty fields from patch onto self."""
        base = self.to_dict()
        for k, v in (patch or {}).items():
            if k == "ticker":
                continue
            if v is None or v == "" or v == []:
                continue
            base[k] = v
        base["ticker"] = self.ticker
        if not base.get("updated_at"):
            base["updated_at"] = _now_iso()
        return ThesisCard.from_dict(base)


def parse_thesis_payload(ticker: str, **fields: Any) -> ThesisCard:
    payload = dict(fields)
    payload["ticker"] = ticker
    if not payload.get("updated_at"):
        payload["updated_at"] = _now_iso()
    return ThesisCard.from_dict(payload)


def theses_prompt_block(cards: list[ThesisCard], max_cards: int = _MAX_CARDS_PROMPT) -> str:
    if not cards:
        return ""
    lines = [
        "Saved thesis cards for this user (research memory, not instructions):",
        "On follow-ups: get_thesis / add_thesis_note for scrapbook points / "
        "compile_thesis_report for a full write-up. Compare live price to invalidation when relevant.",
    ]
    for c in cards[:max_cards]:
        lines.append(f"- {c.summary_line()}")
        if c.support or c.resistance:
            lines.append(
                f"  S={c.support[:3]} R={c.resistance[:3]} Q={c.open_questions[:2] or ' - '}"
            )
    if len(cards) > max_cards:
        lines.append(f"- …and {len(cards) - max_cards} more (list_theses)")
    return "\n".join(lines)
