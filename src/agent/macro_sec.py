"""Aggregate rate/macro-relevant SEC filings for the agent answers.

Pulls recent EDGAR listings (and optional risk-factor snippets) for a
rate-sensitive issuer universe so macro / Fed / rates answers always
include issuer disclosure evidence, not only index tape or odds.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

# Default universes by theme (liquid US names; keep short for latency).
_UNIVERSE: dict[str, list[str]] = {
    "rates": ["JPM", "BAC", "WFC", "STT", "NLY", "AGNC", "SYF", "COF"],
    "housing": ["LEN", "DHI", "TOL", "NLY", "AGNC", "PFSI"],
    "banks": ["JPM", "BAC", "WFC", "C", "USB", "PNC", "STT", "BK"],
    "mreits": ["NLY", "AGNC", "RITM", "TWO", "CIM"],
    "consumer": ["SYF", "COF", "DFS", "AXP", "ALLY"],
    "macro": ["JPM", "BAC", "NLY", "AGNC", "STT", "SYF", "LEN", "XLF"],
}

# XLF is an ETF: skip body snips (no useful 10-K rate risk), keep listing only.
_SKIP_BODY = frozenset({"XLF", "XLE", "XLK", "XLV", "SPY", "QQQ", "IWM", "TLT"})

_THEME_ALIASES: dict[str, str] = {
    "rate": "rates",
    "fed": "rates",
    "fomc": "rates",
    "hike": "rates",
    "hikes": "rates",
    "cut": "rates",
    "cuts": "rates",
    "interest": "rates",
    "monetary": "rates",
    "housing": "housing",
    "mortgage": "housing",
    "homebuilder": "housing",
    "homebuilders": "housing",
    "bank": "banks",
    "banks": "banks",
    "mreit": "mreits",
    "mreits": "mreits",
    "reit": "mreits",
    "consumer": "consumer",
    "credit": "consumer",
    "macro": "macro",
    "inflation": "macro",
}

_RATE_KW = re.compile(
    r"(interest\s+rate|federal\s+funds|federal\s+reserve|monetary\s+policy|"
    r"rising\s+(interest\s+)?rates?|rate\s+hike|rate\s+increase|"
    r"net\s+interest|NII|duration|yield\s+curve|SOFR|prime\s+rate|"
    r"cost\s+of\s+(funds|borrowing)|borrowings?\s+adjust)",
    re.I,
)

_FORM_PREF = ("10-K", "10-Q", "8-K")


def normalize_theme(theme: str | None) -> str:
    t = (theme or "rates").strip().lower()
    return _THEME_ALIASES.get(t, t if t in _UNIVERSE else "rates")


def default_universe(theme: str | None = "rates", *, max_n: int = 6) -> list[str]:
    key = normalize_theme(theme)
    names = list(_UNIVERSE.get(key) or _UNIVERSE["rates"])
    # Drop pure ETFs from default body-heavy pack when max is tight
    out: list[str] = []
    for n in names:
        if n not in out:
            out.append(n)
        if len(out) >= max(1, min(int(max_n), 12)):
            break
    return out


def parse_ticker_csv(raw: str | None) -> list[str]:
    if not raw or not str(raw).strip():
        return []
    out: list[str] = []
    for part in re.split(r"[\s,;]+", str(raw).strip()):
        t = re.sub(r"[^A-Za-z.]", "", part).upper()
        if 1 <= len(t) <= 5 and t not in out:
            out.append(t)
    return out[:12]


def extract_rate_snippets(text: str, *, max_snips: int = 3, window: int = 140) -> list[str]:
    """Windows around interest-rate language in a filing body."""
    if not text:
        return []
    snips: list[str] = []
    seen: set[str] = set()
    for m in _RATE_KW.finditer(text):
        start = max(0, m.start() - window)
        end = min(len(text), m.end() + window)
        chunk = re.sub(r"\s+", " ", text[start:end]).strip()
        if len(chunk) < 40:
            continue
        # Dedup by mid hash of first 80 chars
        key = chunk[:80].lower()
        if key in seen:
            continue
        seen.add(key)
        if start > 0:
            chunk = "…" + chunk
        if end < len(text):
            chunk = chunk + "…"
        snips.append(chunk)
        if len(snips) >= max_snips:
            break
    return snips


def pick_body_filing(filings: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Prefer 10-K then 10-Q then 8-K with a usable URL."""
    by_form: dict[str, dict[str, Any]] = {}
    for f in filings or []:
        if not isinstance(f, dict):
            continue
        form = str(f.get("form") or "").upper()
        url = f.get("url")
        if not url:
            continue
        for pref in _FORM_PREF:
            if form.startswith(pref) and pref not in by_form:
                by_form[pref] = f
    for pref in _FORM_PREF:
        if pref in by_form:
            return by_form[pref]
    for f in filings or []:
        if isinstance(f, dict) and f.get("url"):
            return f
    return None


def build_macro_sec_pack(
    *,
    theme: str = "rates",
    tickers: list[str] | None = None,
    max_tickers: int = 6,
    filings_per: int = 4,
    include_snippets: bool = True,
    fetch_filings: Callable[[str, int, str], dict[str, Any]] | None = None,
    fetch_body: Callable[[str, int], dict[str, Any]] | None = None,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Aggregate recent filings + optional rate-risk snippets.

    fetch_filings(ticker, limit, form_types) -> tool-style dict with value.filings
    fetch_body(url, max_chars) -> dict with text or error
    """
    theme_n = normalize_theme(theme)
    names = list(tickers or []) or default_universe(theme_n, max_n=max_tickers)
    names = names[: max(1, min(int(max_tickers), 12))]
    filings_per = max(1, min(int(filings_per), 10))

    if fetch_filings is None:
        return {
            "ok": False,
            "error": "fetch_filings not provided",
            "theme": theme_n,
            "tickers": names,
            "issuers": [],
            "summary_lines": [],
        }

    form_types = "10-K,10-Q,8-K"
    issuers: list[dict[str, Any]] = []
    errors: list[str] = []

    def _one_list(tk: str) -> tuple[str, dict[str, Any]]:
        try:
            raw = fetch_filings(tk, filings_per, form_types)
        except Exception as e:
            return tk, {"error": f"{type(e).__name__}: {e}"}
        return tk, raw if isinstance(raw, dict) else {"error": "bad_listing"}

    list_by_tk: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(names) or 1))) as pool:
        futs = [pool.submit(_one_list, tk) for tk in names]
        for fut in as_completed(futs):
            tk, raw = fut.result()
            list_by_tk[tk] = raw

    # Preserve input order
    body_jobs: list[tuple[str, str, str]] = []  # ticker, form, url
    for tk in names:
        raw = list_by_tk.get(tk) or {}
        if raw.get("error"):
            errors.append(f"{tk}: {raw.get('error')}")
            issuers.append({"ticker": tk, "ok": False, "error": raw.get("error"), "filings": []})
            continue
        val = raw.get("value") if isinstance(raw.get("value"), dict) else raw
        if not isinstance(val, dict):
            issuers.append({"ticker": tk, "ok": False, "error": "empty", "filings": []})
            continue
        filings = val.get("filings") or []
        if not isinstance(filings, list):
            filings = []
        slim_filings = []
        for f in filings[:filings_per]:
            if not isinstance(f, dict):
                continue
            slim_filings.append(
                {
                    "form": f.get("form"),
                    "filed": f.get("filed"),
                    "description": f.get("description"),
                    "items": f.get("items"),
                    "summary": f.get("summary"),
                    "url": f.get("url"),
                    "accession": f.get("accession"),
                }
            )
        row: dict[str, Any] = {
            "ticker": tk,
            "ok": True,
            "company": val.get("company"),
            "cik": val.get("cik"),
            "filings": slim_filings,
            "count": len(slim_filings),
            "snippets": [],
            "body_form": None,
            "body_url": None,
        }
        issuers.append(row)
        if include_snippets and tk not in _SKIP_BODY and fetch_body is not None:
            pick = pick_body_filing(slim_filings)
            if pick and pick.get("url"):
                body_jobs.append((tk, str(pick.get("form") or ""), str(pick["url"])))

    # Body snippets (capped)
    if include_snippets and fetch_body is not None and body_jobs:
        by_tk = {r["ticker"]: r for r in issuers if r.get("ok")}

        def _one_body(job: tuple[str, str, str]) -> tuple[str, str, str, list[str], str | None]:
            tk, form, url = job
            try:
                body = fetch_body(url, 10_000)
            except Exception as e:
                return tk, form, url, [], f"{type(e).__name__}: {e}"
            if not isinstance(body, dict):
                return tk, form, url, [], "bad_body"
            if body.get("error") or body.get("ok") is False:
                return tk, form, url, [], str(body.get("error") or "fetch failed")
            text = body.get("text") or ""
            return tk, form, url, extract_rate_snippets(text), None

        with ThreadPoolExecutor(max_workers=max(1, min(3, len(body_jobs)))) as pool:
            futs = [pool.submit(_one_body, j) for j in body_jobs[:max_tickers]]
            for fut in as_completed(futs):
                tk, form, url, snips, err = fut.result()
                row = by_tk.get(tk)
                if not row:
                    continue
                row["body_form"] = form
                row["body_url"] = url
                if err:
                    row["body_error"] = err
                else:
                    row["snippets"] = snips

    summary_lines = _summary_lines(theme_n, issuers)
    ok_n = sum(1 for r in issuers if r.get("ok") and r.get("filings"))
    snip_n = sum(len(r.get("snippets") or []) for r in issuers)
    return {
        "ok": ok_n > 0,
        "theme": theme_n,
        "tickers": names,
        "issuers": issuers,
        "issuer_ok": ok_n,
        "snippet_count": snip_n,
        "errors": errors[:8],
        "summary_lines": summary_lines,
        "reliability": "PROBABLE",
        "note": (
            "Issuer EDGAR listings + optional interest-rate risk snippets from "
            "latest 10-K/10-Q/8-K. Not Fed policy itself (Fed does not file with SEC). "
            "Snippets are text windows, not full XBRL parse."
        ),
    }


def _summary_lines(theme: str, issuers: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = [f"SEC rate/macro pack theme={theme}"]
    for row in issuers:
        tk = row.get("ticker") or "?"
        if not row.get("ok"):
            lines.append(f"- {tk}: list failed ({row.get('error') or 'error'})")
            continue
        filings = row.get("filings") or []
        if not filings:
            lines.append(f"- {tk}: no recent 10-K/10-Q/8-K")
            continue
        top = filings[0]
        head = f"- {tk}: {top.get('form')} filed {top.get('filed') or '?'} ({len(filings)} recent)"
        snips = row.get("snippets") or []
        if snips:
            head += f" | rate-risk snip: {snips[0][:160]}"
        elif row.get("body_error"):
            head += f" | body: {row.get('body_error')}"
        lines.append(head)
    return lines


def format_macro_sec_block(pack: dict[str, Any] | None) -> str:
    """Human + model block for loop prefetch (Discord-friendly, grounded)."""
    if not isinstance(pack, dict):
        return (
            "[MACRO SEC PREFETCH] pack missing. Do not invent EDGAR text. Say filings pull failed."
        )
    if pack.get("error") and not pack.get("issuers"):
        return f"[MACRO SEC PREFETCH] failed: {pack.get('error')}. Do not invent filing language."
    lines = [
        "[MACRO SEC PREFETCH] macro_sec_pack already ran. "
        "Ground rate/macro answers on this issuer EDGAR aggregate. "
        "Fed itself does not file with the SEC; these are company disclosures "
        "on interest-rate / monetary-policy risk.",
        f"theme={pack.get('theme')} | issuers_ok={pack.get('issuer_ok')} | "
        f"snippets={pack.get('snippet_count')} | reliability={pack.get('reliability')}",
    ]
    for s in pack.get("summary_lines") or []:
        lines.append(str(s))
    # Compact issuer table for model
    for row in pack.get("issuers") or []:
        if not isinstance(row, dict) or not row.get("ok"):
            continue
        tk = row.get("ticker")
        for f in (row.get("filings") or [])[:2]:
            if not isinstance(f, dict):
                continue
            url = f.get("url") or ""
            lines.append(
                f"  {tk} {f.get('form')} {f.get('filed') or ''} "
                f"{(f.get('description') or '')[:60]} {url}".strip()
            )
        for sn in (row.get("snippets") or [])[:2]:
            lines.append(f"  {tk} SNIP: {sn[:220]}")
    if pack.get("errors"):
        lines.append("errors: " + "; ".join(str(e) for e in pack["errors"][:4]))
    lines.append(
        "Answer shape: (1) whether issuer filings speak to rate hikes / NII / duration, "
        "(2) 3-6 concrete form+date+snip bullets, (3) which sectors light up first "
        "(banks, mREITs, consumer finance, homebuilders). Tag PROBABLE until full body audit."
    )
    text = "\n".join(lines)
    if len(text) > 7000:
        return text[:7000] + "\n…[truncated]"
    return text
