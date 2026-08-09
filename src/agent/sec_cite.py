"""SEC citation harvest + enforce for the agent answers.

Whenever EDGAR data appears in tool results this turn, the final reply must
cite form + filed date with a brief summary and a live EDGAR link when URL
exists. Soft prompt alone fails; this mirrors price_grounding as a hard rail.
"""

from __future__ import annotations

import re
from typing import Any

from src.agent.filing_summary import brief_filing_summary, format_linked_filing

# Tools that can carry filing evidence
_SEC_TOOLS = frozenset(
    {
        "get_sec_filings",
        "get_sec_filing_body",
        "audit_claim",
        "macro_sec_pack",
        "catalyst_pack",
        "dossier_deep",
        "dossier_quick",
        "deep_research",
    }
)

_FORM_RE = re.compile(
    r"\b(10-?K|10-?Q|8-?K|S-1|S-3|424B\d*|DEF\s*14A|13F|SC\s*13[DG]|6-?K|20-?F)\b",
    re.I,
)


def _as_dict(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    # unwrap tool envelope
    if "value" in payload and isinstance(payload.get("value"), dict):
        return payload["value"]
    return payload


def _filing_row(f: dict[str, Any], *, ticker: str = "") -> dict[str, Any] | None:
    if not isinstance(f, dict):
        return None
    form = f.get("form") or f.get("formType") or f.get("type")
    if not form and not f.get("url"):
        return None
    desc = f.get("description") or f.get("primaryDocDescription") or None
    items = f.get("items")
    snippet = f.get("snippet") or None
    summary = f.get("summary") or brief_filing_summary(
        form,
        description=desc if isinstance(desc, str) else None,
        items=items,
        snippet=snippet if isinstance(snippet, str) else None,
        text=f.get("text") if isinstance(f.get("text"), str) else None,
    )
    return {
        "ticker": (ticker or f.get("ticker") or "").upper() or None,
        "form": str(form or "?"),
        "filed": f.get("filed") or f.get("filingDate") or f.get("date") or None,
        "description": desc,
        "items": items,
        "summary": summary,
        "url": f.get("url") or f.get("link") or None,
        "snippet": snippet,
    }


def harvest_sec_cites(tool_name: str, result: Any) -> list[dict[str, Any]]:
    """Pull cite rows from a single tool result."""
    name = (tool_name or "").strip()
    if name not in _SEC_TOOLS:
        return []
    if not isinstance(result, dict) or result.get("error"):
        return []

    val = _as_dict(result)
    cites: list[dict[str, Any]] = []
    ticker = str(val.get("ticker") or "").upper()

    # Direct filings list
    filings = val.get("filings")
    if isinstance(filings, list):
        for f in filings[:8]:
            row = _filing_row(f if isinstance(f, dict) else {}, ticker=ticker)
            if row:
                cites.append(row)

    # macro_sec_pack issuers
    for iss in val.get("issuers") or []:
        if not isinstance(iss, dict):
            continue
        tk = str(iss.get("ticker") or ticker or "").upper()
        for f in (iss.get("filings") or [])[:4]:
            row = _filing_row(f if isinstance(f, dict) else {}, ticker=tk)
            if row:
                snips = iss.get("snippets") or []
                if snips and not row.get("snippet"):
                    row["snippet"] = str(snips[0])[:180]
                    # Refresh summary if body snip adds debt/pricing cues
                    row["summary"] = brief_filing_summary(
                        row.get("form"),
                        description=row.get("description"),
                        items=row.get("items"),
                        snippet=row.get("snippet"),
                    )
                cites.append(row)

    # Nested packs (catalyst / dossier sections)
    parts = val.get("parts") if isinstance(val.get("parts"), dict) else {}
    sections = val.get("sections") if isinstance(val.get("sections"), dict) else {}
    for bag in (parts, sections):
        sec = bag.get("sec_filings") or bag.get("sec") or {}
        if not isinstance(sec, dict):
            continue
        nested_list = sec.get("filings")
        if nested_list is None and isinstance(sec.get("value"), dict):
            nested_list = sec["value"].get("filings")
        if isinstance(nested_list, list):
            for f in nested_list[:6]:
                row = _filing_row(f if isinstance(f, dict) else {}, ticker=ticker)
                if row:
                    cites.append(row)

    # Filing body
    if name == "get_sec_filing_body":
        body = val if val.get("text") or val.get("url") else _as_dict(result)
        if body.get("url") or body.get("text"):
            form = body.get("form") or "filing"
            text = body.get("text") or ""
            cites.append(
                {
                    "ticker": ticker or None,
                    "form": form,
                    "filed": body.get("filed"),
                    "description": "body excerpt",
                    "summary": brief_filing_summary(
                        form,
                        description="body excerpt",
                        text=text if isinstance(text, str) else None,
                    ),
                    "url": body.get("url") or body.get("final_url"),
                    "snippet": (text or "")[:160] or None,
                }
            )

    # audit_claim
    if name == "audit_claim":
        cites.append(
            {
                "ticker": ticker or None,
                "form": val.get("form") or "claim-audit",
                "filed": None,
                "description": "audit_claim",
                "summary": "claim audit",
                "url": val.get("filing_url") or val.get("url"),
                "snippet": (val.get("verdict") or val.get("note") or "")[:120] or None,
            }
        )

    # deep_research report bag may nest sec under phases
    sec_phase = val.get("sec") if isinstance(val.get("sec"), dict) else None
    if sec_phase:
        fl = sec_phase.get("filings")
        if isinstance(fl, dict):
            fl = fl.get("filings") or (fl.get("value") or {}).get("filings")
        if isinstance(fl, list):
            for f in fl[:6]:
                row = _filing_row(f if isinstance(f, dict) else {}, ticker=ticker)
                if row:
                    cites.append(row)
        body = sec_phase.get("body") if isinstance(sec_phase.get("body"), dict) else None
        if body and (body.get("url") or body.get("text")):
            form = body.get("form") or "8-K"
            cites.append(
                {
                    "ticker": ticker or None,
                    "form": form,
                    "filed": body.get("filed"),
                    "summary": brief_filing_summary(
                        form,
                        text=body.get("text") if isinstance(body.get("text"), str) else None,
                    ),
                    "url": body.get("url") or body.get("final_url"),
                    "snippet": (body.get("text") or "")[:160] or None,
                }
            )

    return _dedupe_cites(cites)


def _dedupe_cites(cites: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for c in cites:
        key = f"{c.get('ticker')}|{c.get('form')}|{c.get('filed')}|{c.get('url')}"
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out[:20]


def _cite_line(c: dict[str, Any], *, with_ticker: bool = True) -> str:
    summary = c.get("summary") or brief_filing_summary(
        c.get("form"),
        description=c.get("description") if isinstance(c.get("description"), str) else None,
        items=c.get("items"),
        snippet=c.get("snippet") if isinstance(c.get("snippet"), str) else None,
    )
    return format_linked_filing(
        c.get("form"),
        c.get("filed"),
        summary=summary,
        url=c.get("url"),
        ticker=c.get("ticker") if with_ticker else None,
        probable=True,
        markdown=True,
    )


def format_sec_cite_block(cites: list[dict[str, Any]]) -> str:
    """Inject into the model context when SEC evidence exists this turn."""
    if not cites:
        return ""
    lines = [
        "[SEC CITE RULE] This turn has EDGAR evidence. Your answer MUST cite it.",
        "Format EVERY material filing as a markdown link with a brief summary:",
        "  [FORM YYYY-MM-DD — brief summary](https://www.sec.gov/...) [PROBABLE]",
        "Examples: [8-K 2026-06-26 — Closing 8-K (debt/notes related)](url) [PROBABLE]",
        "Always include the URL when present in Evidence. Never invent filing text.",
        "Prefer one short SEC bullet block. Tag PROBABLE until body audit.",
        "Evidence:",
    ]
    for c in cites[:10]:
        line = _cite_line(c, with_ticker=True)
        if c.get("snippet") and "snip:" not in line:
            line += f" | snip: {str(c['snippet'])[:140]}"
        lines.append(f"- {line}")
    return "\n".join(lines)


def reply_has_sec_citation(text: str, cites: list[dict[str, Any]] | None = None) -> bool:
    """Heuristic: answer already mentions SEC form language."""
    t = (text or "").strip()
    if not t:
        return False
    if _FORM_RE.search(t):
        return True
    low = t.lower()
    if "edgar" in low or "sec.gov" in low or "filing" in low or "filings" in low:
        if cites and any(c.get("form") for c in cites):
            if "sec.gov" in low:
                return True
        if "sec.gov" in low:
            return True
    return False


def reply_has_sec_link(text: str) -> bool:
    """True when the reply includes an EDGAR / markdown filing link."""
    t = (text or "").strip().lower()
    if not t:
        return False
    if "sec.gov" in t:
        return True
    # markdown link to any http(s) near form language is weak; require sec.gov above
    return False


def format_sec_footer(cites: list[dict[str, Any]]) -> str:
    """Appended when the model forgot to cite or forgot links."""
    if not cites:
        return ""
    lines = ["", "**SEC filings (EDGAR, this turn):**"]
    for c in cites[:8]:
        lines.append(f"• {_cite_line(c, with_ticker=True)}")
    lines.append("_PROBABLE until full body audit; Fed does not file with the SEC._")
    return "\n".join(lines)


def enforce_sec_citations(
    text: str,
    cites: list[dict[str, Any]] | None,
) -> tuple[str, bool]:
    """If SEC evidence exists and reply lacks form cite or EDGAR link, append footer.

    Returns (final_text, appended).
    """
    cites = cites or []
    if not cites:
        return text or "", False
    body = (text or "").strip()
    urls_present = any((c.get("url") or "").strip() for c in cites)
    has_form = reply_has_sec_citation(body, cites)
    has_link = reply_has_sec_link(body)
    # Require link when we have URLs; always require form language
    if has_form and (has_link or not urls_present):
        return body, False
    footer = format_sec_footer(cites)
    if not body:
        return footer.strip(), True
    # Avoid double-append
    if "**SEC filings (EDGAR, this turn):**" in body or "**SEC (EDGAR, this turn):**" in body:
        return body, False
    return body + footer, True
