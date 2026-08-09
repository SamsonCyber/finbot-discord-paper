"""Brief human labels for SEC filings (list rows + cite rails).

Uses EDGAR items (8-K), primaryDocDescription, and optional body text.
Does not invent facts beyond keywords present in those fields.
"""

from __future__ import annotations

import re
from typing import Any

# 8-K Item → short label (skip 9.01 exhibits-only).
_ITEM_LABELS: dict[str, str] = {
    "1.01": "material agreement",
    "1.02": "agreement termination",
    "2.01": "acquisition close",
    "2.02": "earnings results",
    "2.03": "debt/notes related",
    "2.04": "debt acceleration",
    "2.05": "exit costs",
    "2.06": "impairment",
    "3.01": "delisting notice",
    "3.02": "unregistered equity sale",
    "3.03": "rights modification",
    "4.01": "accountant change",
    "4.02": "non-reliance / restatement risk",
    "5.02": "officer/director change",
    "5.03": "charter/bylaw change",
    "5.07": "shareholder vote",
    "7.01": "Reg FD disclosure",
    "8.01": "material event",
}

_FORM_DEFAULTS: dict[str, str] = {
    "8-K": "Material event 8-K",
    "8-K/A": "Material event 8-K (amendment)",
    "10-Q": "Quarterly report",
    "10-K": "Annual report",
    "S-1": "IPO registration",
    "S-3": "Shelf registration",
    "424B5": "Prospectus supplement (offering)",
    "424B": "Prospectus",
    "SC 13D": "Activist ownership (>5%)",
    "SC 13G": "Passive ownership (>5%)",
    "4": "Insider trade (Form 4)",
    "DEF 14A": "Proxy statement",
    "6-K": "Foreign issuer report",
    "20-F": "Foreign annual report",
    "13F-HR": "13F holdings",
}


def _norm_form(form: str | None) -> str:
    f = re.sub(r"\s+", " ", str(form or "").strip().upper())
    f = f.replace("FORM ", "")
    return f


def parse_items(items: str | list | None) -> list[str]:
    """Parse EDGAR items field ('2.02,9.01' or list) → sorted unique codes."""
    if items is None:
        return []
    if isinstance(items, list):
        raw = ",".join(str(x) for x in items)
    else:
        raw = str(items)
    out: list[str] = []
    for part in re.split(r"[,;\s]+", raw.strip()):
        p = part.strip()
        if not p:
            continue
        # Normalize 2.2 → 2.02 style when possible
        m = re.match(r"^(\d+)\.(\d+)$", p)
        if m:
            p = f"{int(m.group(1))}.{int(m.group(2)):02d}"
        if p not in out:
            out.append(p)
    return out


def _blob(*parts: Any) -> str:
    return " ".join(str(p) for p in parts if p).strip()


def _keyword_summary(blob: str, form_u: str) -> str | None:
    """Specific debt/notes / offering labels when text supports them."""
    if not blob:
        return None
    b = blob.lower()
    is_8k = form_u.startswith("8-K")

    # Debt / notes sequence (common multi-day 8-K stack)
    if is_8k or "note" in b or "debt" in b or "offering" in b:
        if re.search(
            r"\bclos(e|ing|ed)\b.{0,40}\b(note|notes|offering|indenture|debt)\b"
            r"|\b(note|notes|offering|indenture).{0,40}\bclos(e|ing|ed)\b"
            r"|\bclosing\s+(of\s+)?(the\s+)?(offering|sale|issuance)\b",
            b,
        ):
            return "Closing 8-K (debt/notes related)"
        if re.search(
            r"\bpric(e|ing|ed)\b.{0,40}\b(note|notes|offering)\b"
            r"|\b(note|notes).{0,40}\bpric(e|ing|ed)\b"
            r"|\bpricing\s+(of\s+)?(the\s+)?(notes?|offering)\b",
            b,
        ):
            return "Pricing 8-K (notes pricing)"
        if re.search(
            r"\bsenior\s+notes?\b|\bnotes?\s+offering\b|\blaunch.{0,30}\bnotes?\b"
            r"|\bcommenced\b.{0,40}\boffering\b|\bproposed\s+offering\b",
            b,
        ):
            return "Senior Notes launch 8-K"
        if re.search(r"\bindenture\b|\bnotes?\s+due\b|\bconvertible\s+notes?\b", b):
            return "Debt/notes related 8-K"

    if re.search(r"\bearnings\b|\bresults\s+of\s+operations\b|\bquarterly\s+results\b", b):
        return "Earnings 8-K" if is_8k else "Earnings disclosure"
    if re.search(r"\bguidance\b|\boutlook\b", b) and is_8k:
        return "Guidance update 8-K"
    if re.search(r"\bmerger\b|\bacquisition\b|\btender\s+offer\b", b):
        return "M&A related 8-K" if is_8k else "M&A disclosure"
    if re.search(r"\bwarrant\b|\bdilution\b|\bequity\s+offering\b|\batm\b", b):
        return "Equity/warrant / dilution filing"
    if re.search(r"\bbankruptcy\b|\bchapter\s+11\b|\bgoing\s+concern\b", b):
        return "Distress / bankruptcy related"
    return None


def _items_summary(item_codes: list[str], form_u: str) -> str | None:
    if not form_u.startswith("8-K") or not item_codes:
        return None
    labels: list[str] = []
    for code in item_codes:
        if code == "9.01":
            continue
        lab = _ITEM_LABELS.get(code)
        if lab and lab not in labels:
            labels.append(lab)
    if not labels:
        return "Material event 8-K"
    # Prefer the most market-relevant single label
    priority = (
        "debt/notes related",
        "earnings results",
        "acquisition close",
        "material agreement",
        "non-reliance / restatement risk",
        "delisting notice",
        "unregistered equity sale",
        "officer/director change",
    )
    for p in priority:
        if p in labels:
            if p == "debt/notes related":
                return "Debt/notes related 8-K"
            if p == "earnings results":
                return "Earnings 8-K"
            if p == "acquisition close":
                return "Acquisition close 8-K"
            if p == "material agreement":
                return "Material agreement 8-K"
            return f"{p[0].upper() + p[1:]} 8-K"
    if len(labels) == 1:
        lab0 = labels[0]
        if lab0 == "material event":
            return "Material event 8-K"
        return f"{lab0[0].upper() + lab0[1:]} 8-K"
    return f"Material event 8-K ({', '.join(labels[:2])})"


def brief_filing_summary(
    form: str | None = None,
    *,
    description: str | None = None,
    items: str | list | None = None,
    text: str | None = None,
    snippet: str | None = None,
    max_len: int = 72,
) -> str:
    """One short label for Discord / cite lines (no form code, no date)."""
    form_u = _norm_form(form)
    item_codes = parse_items(items)
    blob = _blob(description, items if isinstance(items, str) else ",".join(item_codes), snippet, (text or "")[:1200])

    summary = _keyword_summary(blob, form_u)
    if not summary:
        summary = _items_summary(item_codes, form_u)
    if not summary:
        # Bare EDGAR primaryDocDescription is often just "8-K" — treat as empty
        desc = (description or "").strip()
        if desc and desc.upper() not in {form_u, form_u.replace("-", ""), "FORM " + form_u}:
            if len(desc) > 8 and not re.fullmatch(r"[\d.\s,/-]+", desc):
                summary = desc[:max_len]
    if not summary:
        for key, lab in _FORM_DEFAULTS.items():
            if form_u == key or form_u.startswith(key):
                summary = lab
                break
    if not summary:
        summary = f"{form_u or 'Filing'} disclosure"

    summary = re.sub(r"\s+", " ", summary).strip()
    if len(summary) > max_len:
        summary = summary[: max_len - 1].rstrip() + "…"
    return summary


def enrich_filing_row(f: dict[str, Any], *, body_text: str | None = None) -> dict[str, Any]:
    """Copy filing dict and ensure summary (+ keep items/url)."""
    if not isinstance(f, dict):
        return {}
    out = dict(f)
    form = out.get("form") or out.get("formType") or out.get("type")
    desc = out.get("description") or out.get("primaryDocDescription") or out.get("form_description")
    items = out.get("items")
    text = body_text or out.get("text") or out.get("snippet")
    summary = out.get("summary") or brief_filing_summary(
        form,
        description=desc if isinstance(desc, str) else None,
        items=items,
        text=text if isinstance(text, str) else None,
        snippet=out.get("snippet") if isinstance(out.get("snippet"), str) else None,
    )
    out["summary"] = summary
    if items is not None and "items" not in out:
        out["items"] = items
    return out


def format_linked_filing(
    form: str | None,
    filed: str | None,
    *,
    summary: str | None = None,
    url: str | None = None,
    ticker: str | None = None,
    probable: bool = True,
    markdown: bool = True,
) -> str:
    """Canonical display: [FORM DATE — brief](url) [PROBABLE] or plain + URL."""
    form_u = _norm_form(form) or "?"
    date_s = (filed or "date?").strip()
    label = summary or brief_filing_summary(form_u)
    head = f"{form_u} {date_s} — {label}"
    if ticker:
        head = f"{ticker.upper()} {head}"
    tag = " [PROBABLE]" if probable else ""
    url_s = (url or "").strip()
    if url_s and markdown:
        return f"[{head}]({url_s}){tag}"
    if url_s:
        return f"{head}{tag} | {url_s}"
    return f"{head}{tag}"
