"""Backup fundamentals sources when yfinance fails or returns sparse data.

Chain (fill-only; never overwrite a good primary value):
  1. yfinance (primary, in get_fundamentals)
  2. Finnhub stock/metric  (needs FINNHUB_API_KEY / finnhub_key.txt)
  3. SEC companyfacts XBRL (free, data.sec.gov — already egress-allowed)

Used by the Discord FinBot fund pack on CT200.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

log = logging.getLogger("equity_research.fund_fallbacks")

_UA = "agentResearch research@raven.trade"


def _f(x: Any) -> float | None:
    try:
        if x is None or x == "":
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def _missing(v: Any) -> bool:
    return v is None or v == "" or v == "N/A"


def _fill(dst: dict[str, Any], key: str, value: Any) -> bool:
    """Set dst[key]=value only if missing. Returns True if filled."""
    if not _missing(value) and _missing(dst.get(key)):
        dst[key] = value
        return True
    return False


def _finnhub_key() -> str:
    env = (os.environ.get("FINNHUB_API_KEY") or "").strip()
    if env:
        return env
    secrets_dirs = []
    for raw in (
        os.environ.get("FINBOT_SECRETS_DIR"),
        "/opt/finbot/secrets",
        str(Path.home() / ".secrets"),
    ):
        if raw:
            secrets_dirs.append(Path(raw).expanduser())
    for d in secrets_dirs:
        for name in ("finnhub_key.txt", "finnhub_api_key.txt", "finnhub.txt"):
            p = d / name
            try:
                if p.is_file():
                    k = p.read_text(encoding="utf-8").strip()
                    if k and "PASTE_" not in k:
                        return k
            except Exception:
                continue
    return ""


def fetch_finnhub_metrics(ticker: str) -> dict[str, Any]:
    """Finnhub /stock/metric — ratios, margins, growth. PROBABLE."""
    key = _finnhub_key()
    if not key:
        return {"ok": False, "error": "no_finnhub_key", "source": "finnhub"}
    t = (ticker or "").strip().upper()
    if not t:
        return {"ok": False, "error": "empty ticker", "source": "finnhub"}
    try:
        from src.agent.tools.common import shared_http_client

        client = shared_http_client(timeout=12.0)
        r = client.get(
            "https://finnhub.io/api/v1/stock/metric",
            params={"symbol": t, "metric": "all", "token": key},
            headers={"User-Agent": _UA},
        )
        if r.status_code != 200:
            return {
                "ok": False,
                "error": f"http_{r.status_code}",
                "source": "finnhub",
            }
        data = r.json() or {}
        m = data.get("metric") or {}
        if not isinstance(m, dict) or not m:
            return {"ok": False, "error": "empty_metric", "source": "finnhub"}

        def pct_to_ratio(v: Any) -> float | None:
            x = _f(v)
            if x is None:
                return None
            # Finnhub margins/growth usually already in percent (47.8, 12.7)
            if abs(x) > 1.5:
                return x / 100.0
            return x

        mcap = _f(m.get("marketCapitalization"))
        if mcap is not None:
            # Finnhub market cap is in millions USD
            mcap = mcap * 1_000_000.0

        out = {
            "ok": True,
            "source": "finnhub",
            "reliability": "PROBABLE",
            "market_cap": mcap,
            "pe_ratio": _f(m.get("peTTM") or m.get("peNormalizedAnnual") or m.get("peAnnual")),
            "forward_pe": _f(m.get("forwardPE") or m.get("peExclExtraTTM")),
            "price_to_book": _f(m.get("pbAnnual") or m.get("pbQuarterly")),
            "price_to_sales": _f(m.get("psTTM") or m.get("psAnnual")),
            "gross_margin": pct_to_ratio(m.get("grossMarginTTM") or m.get("grossMarginAnnual")),
            "operating_margin": pct_to_ratio(
                m.get("operatingMarginTTM") or m.get("operatingMarginAnnual")
            ),
            "profit_margin": pct_to_ratio(
                m.get("netProfitMarginTTM") or m.get("netMarginAnnual")
            ),
            "revenue_growth": pct_to_ratio(
                m.get("revenueGrowthTTMYoy") or m.get("revenueGrowthQuarterlyYoy")
            ),
            "earnings_growth": pct_to_ratio(
                m.get("epsGrowthTTMYoy") or m.get("epsGrowthQuarterlyYoy")
            ),
            "current_ratio": _f(m.get("currentRatioAnnual") or m.get("currentRatioQuarterly")),
            "quick_ratio": _f(m.get("quickRatioAnnual") or m.get("quickRatioQuarterly")),
            "debt_to_equity": _f(
                m.get("totalDebt/totalEquityAnnual")
                or m.get("totalDebtToEquityAnnual")
                or m.get("longTermDebt/equityAnnual")
            ),
            "roe": pct_to_ratio(m.get("roeTTM") or m.get("roeRfy") or m.get("roeAnnual")),
            "roa": pct_to_ratio(m.get("roaTTM") or m.get("roaRfy") or m.get("roaAnnual")),
            "fcf_margin": pct_to_ratio(m.get("fcfMarginTTM") or m.get("fcfMarginAnnual")),
            "beta": _f(m.get("beta")),
            "dividend_yield": pct_to_ratio(
                m.get("dividendYieldIndicatedAnnual") or m.get("dividendYieldTTM")
            ),
            "raw_keys": list(m.keys())[:40],
        }
        return out
    except Exception as e:
        log.warning("finnhub metrics %s failed: %s", t, e)
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "source": "finnhub"}


def _sec_latest_usd(concept: dict[str, Any], *, prefer_annual: bool = True) -> float | None:
    """Latest USD value from a us-gaap concept blob."""
    units = (concept or {}).get("units") or {}
    series = units.get("USD") or units.get("usd") or []
    if not isinstance(series, list) or not series:
        return None
    rows = [r for r in series if isinstance(r, dict) and r.get("val") is not None]
    if not rows:
        return None
    if prefer_annual:
        ann = [r for r in rows if str(r.get("fp") or "").upper() in {"FY", ""} or r.get("form") in {"10-K", "10-K/A"}]
        # Prefer 10-K FY frames
        ann = [r for r in rows if str(r.get("form") or "").startswith("10-K")] or ann
        if ann:
            rows = ann
    # Sort by end date
    def _key(r: dict) -> str:
        return str(r.get("end") or r.get("filed") or "")

    rows = sorted(rows, key=_key)
    return _f(rows[-1].get("val"))


def _sec_yoy_usd(concept: dict[str, Any]) -> float | None:
    units = (concept or {}).get("units") or {}
    series = units.get("USD") or []
    if not isinstance(series, list):
        return None
    rows = [
        r
        for r in series
        if isinstance(r, dict)
        and r.get("val") is not None
        and str(r.get("form") or "").startswith("10-K")
    ]
    if len(rows) < 2:
        rows = [r for r in series if isinstance(r, dict) and r.get("val") is not None]
    if len(rows) < 2:
        return None

    def _key(r: dict) -> str:
        return str(r.get("end") or r.get("filed") or "")

    rows = sorted(rows, key=_key)
    curr, prior = _f(rows[-1].get("val")), _f(rows[-2].get("val"))
    if curr is None or prior is None or prior == 0:
        return None
    return (curr - prior) / abs(prior)


def fetch_sec_companyfacts(ticker: str, cik: str | None = None) -> dict[str, Any]:
    """SEC companyfacts XBRL — free balance-sheet / P&L backup. PROBABLE."""
    t = (ticker or "").strip().upper()
    if not cik:
        try:
            from src.analysis.toolkit import _resolve_cik_light

            cik = _resolve_cik_light(t)
        except Exception:
            cik = None
    if not cik:
        return {"ok": False, "error": "cik_not_found", "source": "sec_companyfacts"}
    cik10 = f"{int(cik):010d}"
    try:
        from src.agent.tools.common import shared_http_client

        client = shared_http_client(timeout=25.0)
        r = client.get(
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json",
            headers={"User-Agent": _UA, "Accept": "application/json"},
        )
        if r.status_code != 200:
            return {
                "ok": False,
                "error": f"http_{r.status_code}",
                "source": "sec_companyfacts",
                "cik": cik10,
            }
        data = r.json() or {}
        gaap = ((data.get("facts") or {}).get("us-gaap")) or {}
        if not gaap:
            return {
                "ok": False,
                "error": "no_us_gaap",
                "source": "sec_companyfacts",
                "cik": cik10,
            }

        def pick(*names: str) -> float | None:
            for n in names:
                if n in gaap:
                    v = _sec_latest_usd(gaap[n])
                    if v is not None:
                        return v
            return None

        def yoy(*names: str) -> float | None:
            for n in names:
                if n in gaap:
                    v = _sec_yoy_usd(gaap[n])
                    if v is not None:
                        return v
            return None

        revenue = pick(
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
            "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
        )
        gross = pick("GrossProfit")
        opinc = pick("OperatingIncomeLoss")
        ni = pick("NetIncomeLoss", "ProfitLoss")
        assets = pick("Assets")
        liab = pick("Liabilities", "LiabilitiesAndStockholdersEquity")
        equity = pick(
            "StockholdersEquity",
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        )
        cash = pick(
            "CashAndCashEquivalentsAtCarryingValue",
            "CashCashEquivalentsAndShortTermInvestments",
            "Cash",
        )
        ltd = pick(
            "LongTermDebt",
            "LongTermDebtNoncurrent",
            "LongTermDebtAndCapitalLeaseObligations",
        )
        current_assets = pick("AssetsCurrent")
        current_liab = pick("LiabilitiesCurrent")
        ocf = pick(
            "NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        )
        capex = pick(
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsToAcquireProductiveAssets",
        )
        # Capex often negative in statements; SEC usually positive outflow amount
        fcf = None
        if ocf is not None and capex is not None:
            # Payments* are cash outflows (positive number) → FCF = OCF - capex
            fcf = ocf - abs(capex)

        gross_margin = (gross / revenue) if gross is not None and revenue else None
        op_margin = (opinc / revenue) if opinc is not None and revenue else None
        profit_margin = (ni / revenue) if ni is not None and revenue else None
        current_ratio = (
            (current_assets / current_liab)
            if current_assets is not None and current_liab
            else None
        )
        dte = (ltd / equity) if ltd is not None and equity else None

        return {
            "ok": True,
            "source": "sec_companyfacts",
            "reliability": "PROBABLE",
            "cik": cik10,
            "entity": (data.get("entityName") or ""),
            "revenue": revenue,
            "gross_profit": gross,
            "operating_income": opinc,
            "net_income": ni,
            "total_assets": assets,
            "total_liabilities": liab if liab and (assets is None or liab <= assets * 1.5) else None,
            "stockholders_equity": equity,
            "cash": cash,
            "long_term_debt": ltd,
            "total_debt": ltd,  # incomplete (misses ST debt) but better than empty
            "current_assets": current_assets,
            "current_liabilities": current_liab,
            "operating_cash_flow": ocf,
            "capex": -abs(capex) if capex is not None else None,
            "free_cash_flow": fcf,
            "gross_margin": gross_margin,
            "operating_margin": op_margin,
            "profit_margin": profit_margin,
            "current_ratio": current_ratio,
            "debt_to_equity_ratio": dte,
            "revenue_growth": yoy(
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                "Revenues",
            ),
            "earnings_growth": yoy("NetIncomeLoss", "ProfitLoss"),
            "gross_profit_yoy": yoy("GrossProfit"),
            "fcf_yoy": None,
        }
    except Exception as e:
        log.warning("sec companyfacts %s failed: %s", t, e)
        return {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "source": "sec_companyfacts",
        }


def needs_fund_backup(fund: dict[str, Any]) -> bool:
    """True when primary fund pack is sparse enough to justify fallbacks."""
    # Force path for ops / debugging
    if os.environ.get("FINBOT_FUND_ALWAYS_BACKUP", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return True
    if not fund or fund.get("error"):
        return True
    critical = (
        fund.get("revenue"),
        fund.get("free_cash_flow"),
        fund.get("gross_margin"),
        fund.get("market_cap"),
    )
    missing = sum(1 for v in critical if _missing(v))
    if missing >= 1:
        # Any critical hole triggers backup (Yahoo often drops FCF or rev alone)
        return True
    bs = fund.get("balance_sheet") or {}
    if _missing(fund.get("cash")) and _missing((bs or {}).get("cash")):
        return True
    if _missing(fund.get("total_assets")) and _missing((bs or {}).get("total_assets")):
        return True
    return False


def apply_fund_fallbacks(ticker: str, fund: dict[str, Any]) -> dict[str, Any]:
    """Fill holes in a fundamentals dict. Mutates and returns fund."""
    if fund is None:
        fund = {}
    used: list[str] = list(fund.get("sources_used") or ["yfinance"])
    fills: list[str] = []

    # Always try backups if sparse OR if free_cash_flow / BS empty
    run_backup = needs_fund_backup(fund) or _missing(fund.get("free_cash_flow"))
    if not run_backup and _missing((fund.get("balance_sheet") or {}).get("total_assets")):
        run_backup = True
    if not run_backup:
        fund.setdefault("fallback_used", [])
        return fund

    # 1) Finnhub
    fh = fetch_finnhub_metrics(ticker)
    if fh.get("ok"):
        used.append("finnhub")
        mapping = {
            "market_cap": "market_cap",
            "pe_ratio": "pe_ratio",
            "forward_pe": "forward_pe",
            "price_to_book": "price_to_book",
            "price_to_sales": "price_to_sales",
            "gross_margin": "gross_margin",
            "operating_margin": "operating_margin",
            "profit_margin": "profit_margin",
            "revenue_growth": "revenue_growth",
            "earnings_growth": "earnings_growth",
            "current_ratio": "current_ratio",
            "quick_ratio": "quick_ratio",
            "roe": "roe",
            "roa": "roa",
            "beta": "beta",
            "dividend_yield": "dividend_yield",
            "fcf_margin": "fcf_margin",
        }
        for src_k, dst_k in mapping.items():
            if _fill(fund, dst_k, fh.get(src_k)):
                fills.append(f"finnhub:{dst_k}")
        # debt_to_equity: Finnhub often percent-like or ratio
        dte = _f(fh.get("debt_to_equity"))
        if dte is not None:
            if dte > 5:  # likely percent
                if _fill(fund, "debt_to_equity", dte):
                    fills.append("finnhub:debt_to_equity")
                if _fill(fund, "debt_to_equity_ratio", dte / 100.0):
                    fills.append("finnhub:debt_to_equity_ratio")
            else:
                if _fill(fund, "debt_to_equity_ratio", dte):
                    fills.append("finnhub:debt_to_equity_ratio")

    # 2) SEC companyfacts (strong for BS / absolute $)
    sec = fetch_sec_companyfacts(ticker)
    if sec.get("ok"):
        used.append("sec_companyfacts")
        for k in (
            "revenue",
            "gross_profit",
            "operating_income",
            "net_income",
            "free_cash_flow",
            "operating_cash_flow",
            "capex",
            "gross_margin",
            "operating_margin",
            "profit_margin",
            "current_ratio",
            "debt_to_equity_ratio",
            "revenue_growth",
            "earnings_growth",
            "gross_profit_yoy",
            "cash",
            "total_assets",
            "total_liabilities",
            "stockholders_equity",
            "total_debt",
            "long_term_debt",
            "current_assets",
            "current_liabilities",
        ):
            if _fill(fund, k, sec.get(k)):
                fills.append(f"sec:{k}")
        # balance_sheet subdict
        bs = dict(fund.get("balance_sheet") or {})
        for bk, sk in (
            ("cash", "cash"),
            ("total_assets", "total_assets"),
            ("total_liabilities", "total_liabilities"),
            ("stockholders_equity", "stockholders_equity"),
            ("total_debt", "total_debt"),
            ("long_term_debt", "long_term_debt"),
            ("current_assets", "current_assets"),
            ("current_liabilities", "current_liabilities"),
        ):
            if _fill(bs, bk, sec.get(sk)):
                fills.append(f"sec:bs.{bk}")
        fund["balance_sheet"] = bs

    # Rebuild formatted money fields + ratios dual layers if we filled anything
    if fills:
        from src.analysis.fundamentals_pack import (
            dual_balance_sheet_section,
            dual_ratios_section,
            fmt_money,
            format_company_discord_sections,
        )

        for money_key, fmt_key in (
            ("revenue", "revenue_fmt"),
            ("gross_profit", "gross_profit_fmt"),
            ("free_cash_flow", "fcf_fmt"),
            ("free_cash_flow", "free_cash_flow_fmt"),
            ("operating_cash_flow", "operating_cash_flow_fmt"),
            ("capex", "capex_fmt"),
            ("cash", "cash_fmt"),
            ("total_debt", "total_debt_fmt"),
            ("market_cap", "market_cap_fmt"),
            ("total_assets", "total_assets_fmt"),
            ("total_liabilities", "total_liabilities_fmt"),
            ("stockholders_equity", "stockholders_equity_fmt"),
        ):
            if not _missing(fund.get(money_key)):
                fund[fmt_key] = fmt_money(fund.get(money_key))

        # Keep ratios dict in sync for dual sections
        ratios = dict(fund.get("ratios") or {})
        for k in (
            "revenue",
            "gross_profit",
            "gross_margin",
            "operating_margin",
            "profit_margin",
            "free_cash_flow",
            "fcf_margin",
            "operating_cash_flow",
            "capex",
            "total_debt",
            "cash",
            "current_ratio",
            "debt_to_equity_ratio",
            "revenue_growth",
            "earnings_growth",
            "gross_profit_yoy",
            "total_assets",
            "total_liabilities",
            "stockholders_equity",
            "current_assets",
            "current_liabilities",
            "long_term_debt",
        ):
            if not _missing(fund.get(k)):
                ratios[k] = fund.get(k)
                if k in (
                    "revenue",
                    "gross_profit",
                    "free_cash_flow",
                    "operating_cash_flow",
                    "capex",
                    "total_debt",
                    "cash",
                    "total_assets",
                    "total_liabilities",
                    "stockholders_equity",
                    "current_assets",
                    "current_liabilities",
                    "long_term_debt",
                ):
                    ratios[f"{k}_fmt" if not k.endswith("_fmt") else k] = fmt_money(
                        fund.get(k)
                    )
                    if k == "free_cash_flow":
                        ratios["free_cash_flow_fmt"] = fmt_money(fund.get(k))
        ratios["balance_sheet"] = fund.get("balance_sheet") or ratios.get("balance_sheet")
        # Net debt if possible
        td, cash = _f(ratios.get("total_debt")), _f(ratios.get("cash"))
        if td is not None and cash is not None and _missing(ratios.get("net_debt")):
            ratios["net_debt"] = td - cash
            ratios["net_debt_fmt"] = fmt_money(td - cash)
            fund["net_debt"] = td - cash
            fund["net_debt_fmt"] = ratios["net_debt_fmt"]
        fund["ratios"] = ratios
        fund["balance_sheet_dual"] = dual_balance_sheet_section(ratios)
        fund["pnl_dual"] = dual_ratios_section(ratios)
        try:
            fund["discord_fund_block"] = format_company_discord_sections(
                ratios,
                concentration=fund.get("customer_concentration")
                if isinstance(fund.get("customer_concentration"), dict)
                else None,
                company_name=fund.get("company_name") or ticker,
            )
        except Exception:
            pass
        note = fund.get("source_note") or ""
        fund["source_note"] = (
            (note + "; " if note else "")
            + f"fallbacks filled: {', '.join(fills[:12])}"
            + ("…" if len(fills) > 12 else "")
        )
        fund["reliability"] = "PROBABLE"

    fund["sources_used"] = used
    fund["fallback_used"] = fills
    fund["fallback_sources"] = {
        "finnhub": bool(fh.get("ok")),
        "sec_companyfacts": bool(sec.get("ok")),
    }
    return fund
