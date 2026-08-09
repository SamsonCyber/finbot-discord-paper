"""Company fundamentals pack: ratios, balance sheet, customer concentration.

Used by get_fundamentals, dossier_quick, and deep_research so every company
query gets a consistent Citadel-style quality/leverage/growth block.
"""

from __future__ import annotations

import re
from typing import Any

# ── money / pct helpers ──────────────────────────────────────────────


def fmt_money(n: Any) -> str:
    if n is None:
        return "N/A"
    try:
        v = float(n)
    except (TypeError, ValueError):
        return "N/A"
    av = abs(v)
    sign = "-" if v < 0 else ""
    if av >= 1e12:
        return f"{sign}${av / 1e12:.2f}T"
    if av >= 1e9:
        return f"{sign}${av / 1e9:.2f}B"
    if av >= 1e6:
        return f"{sign}${av / 1e6:.1f}M"
    if av >= 1e3:
        return f"{sign}${av / 1e3:.1f}K"
    return f"{sign}${av:,.0f}"


def fmt_pct(n: Any, *, already_ratio: bool = True) -> str:
    """Format as percent. already_ratio=True means 0.12 → 12%."""
    if n is None:
        return "N/A"
    try:
        v = float(n)
    except (TypeError, ValueError):
        return "N/A"
    if already_ratio and abs(v) <= 5:
        v *= 100.0
    return f"{v:+.1f}%" if v < 0 or already_ratio else f"{v:.1f}%"


def fmt_x(n: Any, nd: int = 2) -> str:
    if n is None:
        return "N/A"
    try:
        return f"{float(n):.{nd}f}x"
    except (TypeError, ValueError):
        return "N/A"


def _f(x: Any) -> float | None:
    try:
        if x is None:
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def _safe_div(a: Any, b: Any) -> float | None:
    aa, bb = _f(a), _f(b)
    if aa is None or bb is None or bb == 0:
        return None
    return aa / bb


def _yoy(curr: Any, prior: Any) -> float | None:
    """Return YoY as a ratio (0.12 = +12%)."""
    c, p = _f(curr), _f(prior)
    if c is None or p is None or p == 0:
        return None
    return (c - p) / abs(p)


def _stmt_series(df: Any, row_names: list[str], n: int = 3) -> list[float | None]:
    """Pull up to n column values for the first matching row name."""
    if df is None:
        return []
    try:
        if getattr(df, "empty", True):
            return []
        for name in row_names:
            if name in df.index:
                vals = []
                for col in list(df.columns)[:n]:
                    try:
                        v = df.loc[name, col]
                        vals.append(float(v) if v is not None and str(v) != "nan" else None)
                    except Exception:
                        vals.append(None)
                return vals
    except Exception:
        return []
    return []


def _stmt_latest(df: Any, row_names: list[str]) -> float | None:
    s = _stmt_series(df, row_names, n=1)
    return s[0] if s else None


# ── statement enrich ─────────────────────────────────────────────────


def pull_statement_metrics(stock: Any) -> dict[str, Any]:
    """YoY top-line / margin / FCF series from annual statements."""
    out: dict[str, Any] = {
        "revenue_annual": [],
        "gross_profit_annual": [],
        "operating_income_annual": [],
        "net_income_annual": [],
        "ebitda_annual": [],
        "fcf_annual": [],
        "ocf_annual": [],
        "capex_annual": [],
        "revenue_yoy": None,
        "gross_profit_yoy": None,
        "operating_income_yoy": None,
        "net_income_yoy": None,
        "ebitda_yoy": None,
        "fcf_yoy": None,
        "gross_profit": None,
        "operating_income": None,
        "net_income_stmt": None,
        "ebitda_stmt": None,
        "fcf_stmt": None,
        "ocf_stmt": None,
        "capex_stmt": None,
    }
    try:
        income = stock.income_stmt
    except Exception:
        income = None
    try:
        cashflow = stock.cashflow
    except Exception:
        cashflow = None
    try:
        balance = stock.balance_sheet
    except Exception:
        balance = None

    rev = _stmt_series(income, ["Total Revenue"], 3)
    gp = _stmt_series(income, ["Gross Profit"], 3)
    opi = _stmt_series(income, ["Operating Income", "Total Operating Income As Reported"], 3)
    ni = _stmt_series(income, ["Net Income", "Net Income Common Stockholders"], 3)
    ebitda = _stmt_series(income, ["EBITDA", "Normalized EBITDA"], 3)
    fcf = _stmt_series(cashflow, ["Free Cash Flow"], 3)
    ocf = _stmt_series(cashflow, ["Operating Cash Flow"], 3)
    capex = _stmt_series(cashflow, ["Capital Expenditure"], 3)

    out["revenue_annual"] = rev
    out["gross_profit_annual"] = gp
    out["operating_income_annual"] = opi
    out["net_income_annual"] = ni
    out["ebitda_annual"] = ebitda
    out["fcf_annual"] = fcf
    out["ocf_annual"] = ocf
    out["capex_annual"] = capex

    if len(rev) >= 2:
        out["revenue_yoy"] = _yoy(rev[0], rev[1])
    if len(gp) >= 2:
        out["gross_profit_yoy"] = _yoy(gp[0], gp[1])
    if len(opi) >= 2:
        out["operating_income_yoy"] = _yoy(opi[0], opi[1])
    if len(ni) >= 2:
        out["net_income_yoy"] = _yoy(ni[0], ni[1])
    if len(ebitda) >= 2:
        out["ebitda_yoy"] = _yoy(ebitda[0], ebitda[1])
    if len(fcf) >= 2:
        out["fcf_yoy"] = _yoy(fcf[0], fcf[1])

    out["gross_profit"] = gp[0] if gp else None
    out["operating_income"] = opi[0] if opi else None
    out["net_income_stmt"] = ni[0] if ni else None
    out["ebitda_stmt"] = ebitda[0] if ebitda else None
    out["fcf_stmt"] = fcf[0] if fcf else None
    out["ocf_stmt"] = ocf[0] if ocf else None
    out["capex_stmt"] = capex[0] if capex else None

    # Balance sheet line items (latest column)
    bs = {
        "cash": _stmt_latest(
            balance,
            [
                "Cash Cash Equivalents And Short Term Investments",
                "Cash And Cash Equivalents",
            ],
        ),
        "cash_only": _stmt_latest(balance, ["Cash And Cash Equivalents"]),
        "current_assets": _stmt_latest(balance, ["Current Assets"]),
        "total_assets": _stmt_latest(balance, ["Total Assets"]),
        "current_liabilities": _stmt_latest(balance, ["Current Liabilities"]),
        "total_liabilities": _stmt_latest(
            balance, ["Total Liabilities Net Minority Interest", "Total Liabilities"]
        ),
        "stockholders_equity": _stmt_latest(
            balance, ["Stockholders Equity", "Common Stock Equity"]
        ),
        "total_debt": _stmt_latest(balance, ["Total Debt"]),
        "net_debt": _stmt_latest(balance, ["Net Debt"]),
        "long_term_debt": _stmt_latest(
            balance, ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"]
        ),
        "working_capital": _stmt_latest(balance, ["Working Capital"]),
    }
    out["balance_sheet"] = bs
    return out


def build_ratio_pack(info: dict[str, Any], stmts: dict[str, Any]) -> dict[str, Any]:
    """Top-line, margins, FCF, leverage, growth — one dict for tools + Discord."""

    def g(key: str, default=None):
        return info.get(key, default)

    revenue = g("totalRevenue")
    if revenue is None and stmts.get("revenue_annual"):
        revenue = stmts["revenue_annual"][0]
    gross_profit = g("grossProfits") or stmts.get("gross_profit")
    ebitda = g("ebitda") or stmts.get("ebitda_stmt")
    fcf = g("freeCashflow") or stmts.get("fcf_stmt")
    ocf = g("operatingCashflow") or stmts.get("ocf_stmt")
    total_debt = g("totalDebt")
    bs = stmts.get("balance_sheet") or {}
    if total_debt is None:
        total_debt = bs.get("total_debt")
    cash = g("totalCash") or bs.get("cash")
    net_debt = bs.get("net_debt")
    if net_debt is None and total_debt is not None and cash is not None:
        try:
            net_debt = float(total_debt) - float(cash)
        except (TypeError, ValueError):
            net_debt = None
    equity = bs.get("stockholders_equity")
    total_assets = bs.get("total_assets")
    current_assets = bs.get("current_assets")
    current_liab = bs.get("current_liabilities")
    total_liab = bs.get("total_liabilities")

    gross_margin = g("grossMargins")
    if gross_margin is None and gross_profit is not None and revenue:
        gross_margin = _safe_div(gross_profit, revenue)
    op_margin = g("operatingMargins")
    profit_margin = g("profitMargins")
    ebitda_margin = g("ebitdaMargins")
    if ebitda_margin is None and ebitda is not None and revenue:
        ebitda_margin = _safe_div(ebitda, revenue)
    fcf_margin = _safe_div(fcf, revenue) if fcf is not None and revenue else None

    # Leverage: prefer info debtToEquity (often % like 79.5), normalize to ratio
    dte_raw = g("debtToEquity")
    dte = _f(dte_raw)
    if dte is not None and dte > 5:
        # yfinance often reports 79.5 meaning 0.795x; keep both views
        dte_ratio = dte / 100.0
        dte_display = dte  # as reported (%)
    elif dte is not None:
        dte_ratio = dte
        dte_display = dte * 100.0
    else:
        dte_ratio = _safe_div(total_debt, equity)
        dte_display = (dte_ratio * 100.0) if dte_ratio is not None else None

    net_debt_ebitda = _safe_div(net_debt, ebitda) if net_debt is not None and ebitda else None
    debt_ebitda = _safe_div(total_debt, ebitda) if total_debt is not None and ebitda else None
    current_ratio = g("currentRatio") or _safe_div(current_assets, current_liab)
    quick_ratio = g("quickRatio")
    interest_coverage = g("interestCoverage")  # often missing on yfinance

    rev_growth = g("revenueGrowth")
    if rev_growth is None:
        rev_growth = stmts.get("revenue_yoy")
    earn_growth = g("earningsGrowth")
    if earn_growth is None:
        earn_growth = stmts.get("net_income_yoy")

    return {
        # Top line
        "revenue": revenue,
        "revenue_fmt": fmt_money(revenue),
        "gross_profit": gross_profit,
        "gross_profit_fmt": fmt_money(gross_profit),
        "operating_income": stmts.get("operating_income") or g("operatingCashflow"),
        "operating_income_fmt": fmt_money(stmts.get("operating_income")),
        "ebitda": ebitda,
        "ebitda_fmt": fmt_money(ebitda),
        "net_income": stmts.get("net_income_stmt"),
        "net_income_fmt": fmt_money(stmts.get("net_income_stmt")),
        # Margins (ratios 0-1)
        "gross_margin": gross_margin,
        "operating_margin": op_margin,
        "profit_margin": profit_margin,
        "ebitda_margin": ebitda_margin,
        "fcf_margin": fcf_margin,
        # Cash flow
        "free_cash_flow": fcf,
        "free_cash_flow_fmt": fmt_money(fcf),
        "operating_cash_flow": ocf,
        "operating_cash_flow_fmt": fmt_money(ocf),
        "capex": stmts.get("capex_stmt"),
        "capex_fmt": fmt_money(stmts.get("capex_stmt")),
        # Leverage / liquidity
        "total_debt": total_debt,
        "total_debt_fmt": fmt_money(total_debt),
        "net_debt": net_debt,
        "net_debt_fmt": fmt_money(net_debt),
        "cash": cash,
        "cash_fmt": fmt_money(cash),
        "debt_to_equity_pct": dte_display,
        "debt_to_equity_ratio": dte_ratio,
        "net_debt_to_ebitda": net_debt_ebitda,
        "debt_to_ebitda": debt_ebitda,
        "current_ratio": current_ratio,
        "quick_ratio": quick_ratio,
        "interest_coverage": interest_coverage,
        # Growth
        "revenue_growth": rev_growth,
        "earnings_growth": earn_growth,
        "gross_profit_yoy": stmts.get("gross_profit_yoy"),
        "operating_income_yoy": stmts.get("operating_income_yoy"),
        "fcf_yoy": stmts.get("fcf_yoy"),
        "ebitda_yoy": stmts.get("ebitda_yoy"),
        # BS totals (for dual section)
        "total_assets": total_assets,
        "total_assets_fmt": fmt_money(total_assets),
        "total_liabilities": total_liab,
        "total_liabilities_fmt": fmt_money(total_liab),
        "stockholders_equity": equity,
        "stockholders_equity_fmt": fmt_money(equity),
        "current_assets": current_assets,
        "current_assets_fmt": fmt_money(current_assets),
        "current_liabilities": current_liab,
        "current_liabilities_fmt": fmt_money(current_liab),
        "working_capital": bs.get("working_capital"),
        "working_capital_fmt": fmt_money(bs.get("working_capital")),
        "long_term_debt": bs.get("long_term_debt"),
        "long_term_debt_fmt": fmt_money(bs.get("long_term_debt")),
        "balance_sheet": bs,
        "reliability": "PROBABLE",
        "source_note": "yfinance statements + info; PROBABLE until EDGAR XBRL confirms",
    }


def dual_balance_sheet_section(ratios: dict[str, Any]) -> dict[str, Any]:
    """Technical + plain-English balance sheet breakdown."""
    cash = ratios.get("cash")
    ca = ratios.get("current_assets")
    ta = ratios.get("total_assets")
    cl = ratios.get("current_liabilities")
    tl = ratios.get("total_liabilities")
    eq = ratios.get("stockholders_equity")
    td = ratios.get("total_debt")
    nd = ratios.get("net_debt")
    wc = ratios.get("working_capital")
    cr = ratios.get("current_ratio")
    dte = ratios.get("debt_to_equity_ratio")
    nde = ratios.get("net_debt_to_ebitda")

    tech_lines = [
        f"Cash & ST investments: {fmt_money(cash)}",
        f"Current assets: {fmt_money(ca)} · Current liabilities: {fmt_money(cl)}",
        f"Total assets: {fmt_money(ta)} · Total liabilities: {fmt_money(tl)}",
        f"Stockholders' equity: {fmt_money(eq)}",
        f"Total debt: {fmt_money(td)} · Net debt: {fmt_money(nd)}",
        f"Working capital: {fmt_money(wc)} · Current ratio: {fmt_x(cr)}",
        f"D/E (ratio): {fmt_x(dte)} · Net debt/EBITDA: {fmt_x(nde)}",
    ]

    # Plain English
    plain_bits: list[str] = []
    if cash is not None:
        plain_bits.append(f"They hold about {fmt_money(cash)} in cash-like assets.")
    if cr is not None:
        cr_f = _f(cr)
        if cr_f is not None:
            if cr_f >= 1.5:
                plain_bits.append(
                    f"Short-term bills look covered (current ratio {fmt_x(cr)})."
                )
            elif cr_f >= 1.0:
                plain_bits.append(
                    f"They can roughly cover near-term bills (current ratio {fmt_x(cr)})."
                )
            else:
                plain_bits.append(
                    f"Near-term bills may exceed liquid assets (current ratio {fmt_x(cr)})."
                )
    if nd is not None:
        nd_f = _f(nd)
        if nd_f is not None:
            if nd_f < 0:
                plain_bits.append(
                    f"Net cash position (more cash than debt by {fmt_money(abs(nd_f))})."
                )
            else:
                plain_bits.append(f"Debt after cash is about {fmt_money(nd)}.")
    if dte is not None:
        dte_f = _f(dte)
        if dte_f is not None:
            if dte_f < 0.5:
                plain_bits.append("Leverage vs equity looks modest.")
            elif dte_f < 1.5:
                plain_bits.append("Leverage vs equity is moderate.")
            else:
                plain_bits.append("Leverage vs equity is high (debt heavy).")
    if nde is not None:
        nde_f = _f(nde)
        if nde_f is not None:
            if nde_f < 1:
                plain_bits.append("Net debt is low vs earnings power (EBITDA).")
            elif nde_f < 3:
                plain_bits.append("Net debt is manageable vs EBITDA.")
            else:
                plain_bits.append("Net debt is elevated vs EBITDA (refi / rate risk).")
    if not plain_bits:
        plain_bits.append("Balance sheet fields incomplete from the data source.")

    return {
        "technical": tech_lines,
        "plain": plain_bits,
        "technical_text": "\n".join(f"• {x}" for x in tech_lines),
        "plain_text": " ".join(plain_bits),
    }


def dual_ratios_section(ratios: dict[str, Any]) -> dict[str, Any]:
    """Technical + plain for P&L / FCF / growth."""
    tech = [
        f"Revenue: {ratios.get('revenue_fmt', 'N/A')} "
        f"(YoY {fmt_pct(ratios.get('revenue_growth'))})",
        f"Gross profit: {ratios.get('gross_profit_fmt', 'N/A')} · "
        f"GM {fmt_pct(ratios.get('gross_margin'))}",
        f"Op margin {fmt_pct(ratios.get('operating_margin'))} · "
        f"Net margin {fmt_pct(ratios.get('profit_margin'))} · "
        f"EBITDA margin {fmt_pct(ratios.get('ebitda_margin'))}",
        f"FCF: {ratios.get('free_cash_flow_fmt', 'N/A')} "
        f"(margin {fmt_pct(ratios.get('fcf_margin'))}, "
        f"YoY {fmt_pct(ratios.get('fcf_yoy'))})",
        f"OCF: {ratios.get('operating_cash_flow_fmt', 'N/A')} · "
        f"Capex: {ratios.get('capex_fmt', 'N/A')}",
        f"Earnings growth YoY: {fmt_pct(ratios.get('earnings_growth'))}",
    ]

    plain: list[str] = []
    rev_g = _f(ratios.get("revenue_growth"))
    if rev_g is not None:
        if rev_g >= 0.15:
            plain.append(f"Sales are growing fast ({fmt_pct(rev_g)} YoY).")
        elif rev_g >= 0.03:
            plain.append(f"Sales are growing steadily ({fmt_pct(rev_g)} YoY).")
        elif rev_g >= 0:
            plain.append(f"Sales are roughly flat ({fmt_pct(rev_g)} YoY).")
        else:
            plain.append(f"Sales are shrinking ({fmt_pct(rev_g)} YoY).")
    gm = _f(ratios.get("gross_margin"))
    if gm is not None:
        if gm >= 0.5:
            plain.append(f"Gross margin is strong ({fmt_pct(gm)}).")
        elif gm >= 0.3:
            plain.append(f"Gross margin is solid ({fmt_pct(gm)}).")
        else:
            plain.append(f"Gross margin is thin ({fmt_pct(gm)}).")
    fcf = _f(ratios.get("free_cash_flow"))
    if fcf is not None:
        if fcf > 0:
            plain.append(
                f"They generate free cash flow ({ratios.get('free_cash_flow_fmt')}) "
                "after reinvestment."
            )
        else:
            plain.append(
                f"Free cash flow is negative ({ratios.get('free_cash_flow_fmt')}); "
                "they are consuming cash."
            )
    if not plain:
        plain.append("Income / cash-flow story incomplete from the data source.")

    return {
        "technical": tech,
        "plain": plain,
        "technical_text": "\n".join(f"• {x}" for x in tech),
        "plain_text": " ".join(plain),
    }


# ── Customer concentration (10-K text scrape) ────────────────────────

_CONC_PATTERNS = [
    # "Customer X accounted for approximately 12% of our revenue"
    re.compile(
        r"(?P<span>.{0,80}?)(?P<who>(?:one|a single|our largest|a major|the largest|"
        r"no single|no individual|any single|any one)\s+(?:customer|client|buyer|"
        r"distributor|partner)|[A-Z][\w&.\-]{1,40}(?:\s+[A-Z][\w&.\-]{1,30}){0,4})"
        r"\s+(?:accounted for|represented|comprised|contributed|constituted)\s+"
        r"(?:approximately\s+|about\s+|roughly\s+)?(?P<pct>\d{1,2}(?:\.\d+)?)\s*%\s+"
        r"of\s+(?:our\s+|the\s+Company.?s\s+|net\s+|total\s+)?(?:consolidated\s+)?"
        r"(?:net\s+)?(?:sales|revenues?|net sales)",
        re.I,
    ),
    re.compile(
        r"(?P<span>customers?\s+(?:accounting|that accounted)\s+for\s+"
        r"(?:approximately\s+|about\s+)?(?P<pct>\d{1,2}(?:\.\d+)?)\s*%\s+or more"
        r"\s+of\s+(?:our\s+)?(?:net\s+)?(?:sales|revenues?))",
        re.I,
    ),
    re.compile(
        r"(?P<span>(?:no|none of our)\s+(?:single\s+)?customer\s+"
        r"(?:accounted for|represented)\s+(?:more than\s+)?"
        r"(?:approximately\s+)?(?P<pct>\d{1,2}(?:\.\d+)?)\s*%)",
        re.I,
    ),
    re.compile(
        r"(?P<span>customer concentration[^.]{0,160}\d{1,2}(?:\.\d+)?\s*%)",
        re.I,
    ),
    re.compile(
        r"(?P<span>concentration of credit risk[^.]{0,200})",
        re.I,
    ),
]


_CONC_KEYWORDS = (
    "customer concentration",
    "major customer",
    "significant customer",
    "largest customer",
    "accounted for approximately",
    "accounted for about",
    "accounted for more than",
    "no single customer",
    "no individual customer",
    "concentration of credit risk",
    "percent of net sales",
    "percent of our revenue",
    "% of net sales",
    "% of our net sales",
    "% of revenue",
    "% of our revenue",
    "customers accounting for",
)


def concentration_keyword_windows(
    text: str,
    *,
    window: int = 450,
    max_windows: int = 24,
) -> str:
    """Pull plain-text neighborhoods around concentration keywords.

    Modern 10-K HTML starts with cover/XBRL junk; real customer language sits
    deep in Risk Factors / Notes. Scanning windows beats truncating the head.
    """
    raw = text or ""
    if not raw:
        return ""
    low = raw.lower()
    spans: list[tuple[int, int]] = []
    for kw in _CONC_KEYWORDS:
        start = 0
        while True:
            i = low.find(kw, start)
            if i < 0:
                break
            a = max(0, i - window)
            b = min(len(raw), i + len(kw) + window)
            spans.append((a, b))
            start = i + max(len(kw), 1)
            if len(spans) >= max_windows * 3:
                break
        if len(spans) >= max_windows * 3:
            break
    if not spans:
        return ""
    # Merge overlapping spans
    spans.sort()
    merged: list[list[int]] = []
    for a, b in spans:
        if not merged or a > merged[-1][1] + 40:
            merged.append([a, b])
        else:
            merged[-1][1] = max(merged[-1][1], b)
        if len(merged) >= max_windows:
            break
    parts = [re.sub(r"\s+", " ", raw[a:b]).strip() for a, b in merged]
    return "\n...\n".join(p for p in parts if p)


def extract_customer_concentration(text: str, *, max_hits: int = 8) -> dict[str, Any]:
    """Parse concentration language from 10-K / 10-Q plain text."""
    full = text or ""
    # Prefer keyword windows so we are not stuck in XBRL/header head
    windowed = concentration_keyword_windows(full)
    raw = re.sub(r"\s+", " ", (windowed or full)).strip()
    if not raw:
        return {
            "found": False,
            "hits": [],
            "summary": "No filing text to scan.",
            "reliability": "UNSURE",
        }

    hits: list[dict[str, Any]] = []
    seen: set[str] = set()
    for pat in _CONC_PATTERNS:
        for m in pat.finditer(raw):
            span = (m.groupdict().get("span") or m.group(0) or "").strip()
            span = re.sub(r"\s+", " ", span)[:280]
            key = span.lower()[:120]
            if not span or key in seen:
                continue
            seen.add(key)
            pct = m.groupdict().get("pct")
            who = m.groupdict().get("who")
            try:
                pct_f = float(pct) if pct is not None else None
            except (TypeError, ValueError):
                pct_f = None
            hits.append(
                {
                    "excerpt": span,
                    "pct": pct_f,
                    "who": (who or "").strip()[:80] or None,
                }
            )
            if len(hits) >= max_hits:
                break
        if len(hits) >= max_hits:
            break

    if not hits:
        # Soft keyword presence (on full or windowed)
        low = raw.lower()
        soft = any(k in low for k in _CONC_KEYWORDS[:8])
        return {
            "found": soft,
            "hits": [],
            "summary": (
                "Filing mentions concentration themes but no clean % extract."
                if soft
                else "No clear customer-concentration disclosure found in excerpt."
            ),
            "reliability": "PROBABLE" if soft else "UNSURE",
            "keyword_only": soft,
            "windows_used": bool(windowed),
        }

    # Risk heuristic from max named %
    pcts = [h["pct"] for h in hits if h.get("pct") is not None]
    max_pct = max(pcts) if pcts else None
    if max_pct is not None:
        if max_pct >= 20:
            risk = "high"
        elif max_pct >= 10:
            risk = "elevated"
        else:
            risk = "moderate"
        summary = (
            f"Largest extracted concentration signal ~{max_pct:.0f}% "
            f"({risk} customer-concentration risk). PROBABLE from filing text."
        )
    else:
        risk = "unknown"
        summary = (
            f"Found {len(hits)} concentration-related excerpt(s); "
            "no clean percentage parsed."
        )

    return {
        "found": True,
        "hits": hits,
        "max_pct": max_pct,
        "risk": risk,
        "summary": summary,
        "reliability": "PROBABLE",
        "windows_used": bool(windowed),
    }


def format_company_discord_sections(
    ratios: dict[str, Any],
    *,
    concentration: dict[str, Any] | None = None,
    company_name: str = "",
) -> str:
    """Discord-ready dual-layer fundamentals + BS + concentration block."""
    name = company_name or "Company"
    bs = dual_balance_sheet_section(ratios)
    pl = dual_ratios_section(ratios)
    lines: list[str] = []
    lines.append(f"**{name} · fundamentals pack** · PROBABLE (yfinance)")
    lines.append("")
    lines.append("**P&L / cash flow · technical**")
    lines.extend(f"• {x}" for x in pl["technical"])
    lines.append("**P&L / cash flow · plain**")
    lines.append(pl["plain_text"])
    lines.append("")
    lines.append("**Balance sheet · technical**")
    lines.extend(f"• {x}" for x in bs["technical"])
    lines.append("**Balance sheet · plain**")
    lines.append(bs["plain_text"])
    if concentration:
        lines.append("")
        lines.append("**Customer concentration** · PROBABLE (EDGAR text)")
        lines.append(concentration.get("summary") or "_no scan_")
        for h in (concentration.get("hits") or [])[:3]:
            if isinstance(h, dict) and h.get("excerpt"):
                lines.append(f"• _{h['excerpt'][:200]}_")
    lines.append("")
    lines.append(
        "_Tag: funds/SI = PROBABLE until EDGAR XBRL or full 10-K body confirms._"
    )
    return "\n".join(lines)
