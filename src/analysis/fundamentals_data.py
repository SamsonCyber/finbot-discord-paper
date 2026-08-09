"""Split from toolkit for maintainability. Prefer importing via toolkit facade."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np

from src.analysis.yf_common import (  # noqa: F401
    _dossier_parallel_enabled,
    _ema,
    _env_flag,
    _fast_info_52w_enabled,
    _fnum,
    _get_history,
    _get_ticker_info,
    _hist_cache_enabled,
    _info_cache_enabled,
    _macro_batch_enabled,
    _require_yfinance,
    _us_equity_session,
    _year_high_low,
    clear_history_cache,
    clear_info_cache,
    get_session_aware_quote,
    history_cache_stats,
    yf,
)

# ── Fundamentals ─────────────────────────────────────────────────────


def get_customer_concentration(ticker: str) -> dict:
    """Scan latest 10-K/10-Q body text for customer concentration language.

    Soft-fails to found=False when EDGAR body is unavailable. Never invents %.
    """
    t = (ticker or "").strip().upper()
    if not t:
        return {"found": False, "hits": [], "summary": "empty ticker", "reliability": "UNSURE"}
    try:
        from src.analysis.fundamentals_pack import extract_customer_concentration
    except Exception as e:
        return {
            "found": False,
            "hits": [],
            "summary": f"extract unavailable: {type(e).__name__}",
            "reliability": "UNSURE",
        }
    # Prefer EDGAR body via research path if available; else empty scan.
    body = ""
    try:
        from src.agent.edgar_body import fetch_best_10k_or_10q_body

        raw = fetch_best_10k_or_10q_body(t)
        if isinstance(raw, dict):
            body = raw.get("text") or raw.get("body") or ""
        elif isinstance(raw, str):
            body = raw
    except Exception:
        body = ""
    if not body:
        return {
            "found": False,
            "hits": [],
            "summary": "No 10-K/10-Q body available to scan.",
            "reliability": "UNSURE",
            "ticker": t,
        }
    out = extract_customer_concentration(body)
    if isinstance(out, dict):
        out.setdefault("ticker", t)
    return out


def get_fundamentals(ticker: str) -> dict:
    """
    Fetch company fundamentals via yfinance.

    Returns: P/E, market cap, revenue, earnings, margins, analyst targets.
    This is what the fundamentals analyst uses to evaluate valuation.
    """
    _require_yfinance()

    stock = yf.Ticker(ticker)
    info = _get_ticker_info(ticker)

    # Safely extract with defaults
    def _get(key, default=None):
        return info.get(key, default)

    # Earnings history (use income_stmt instead of deprecated quarterly_earnings)
    # Skip when FINBOT_FUND_SKIP_STMTS=1 (info-only fast path for agent turns).
    recent_earnings: list = []
    latest_rec: dict = {}
    skip_stmts = os.environ.get("FINBOT_FUND_SKIP_STMTS", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if not skip_stmts:
        try:
            income = stock.quarterly_income_stmt
            if income is not None and not income.empty:
                for col in list(income.columns)[:4]:
                    rev = income.loc["Total Revenue", col] if "Total Revenue" in income.index else 0
                    ni = income.loc["Net Income", col] if "Net Income" in income.index else 0
                    recent_earnings.append({
                        "quarter": str(col.date()) if hasattr(col, 'date') else str(col),
                        "revenue": int(rev) if rev else 0,
                        "earnings": int(ni) if ni else 0,
                    })
        except Exception:
            recent_earnings = []

        # Analyst recommendations
        try:
            recs = stock.recommendations
            if recs is not None and not recs.empty:
                latest_rec = recs.tail(1).to_dict('records')[0] if len(recs) > 0 else {}
            else:
                latest_rec = {}
        except Exception:
            latest_rec = {}

    market_cap = _get("marketCap")
    revenue = _get("totalRevenue")
    pe = _get("trailingPE")
    fpe = _get("forwardPE")
    profit_margin = _get("profitMargins")
    operating_margin = _get("operatingMargins")
    price = _get("currentPrice") or _get("regularMarketPrice")

    # Sanity flags for junk yfinance rows (small-cap / one-time items)
    data_quality_flags = []
    data_quality = "ok"
    for row in recent_earnings:
        rev = abs(float(row.get("revenue") or 0))
        earn = abs(float(row.get("earnings") or 0))
        if rev > 0 and earn > 3.0 * rev:
            data_quality_flags.append(
                f"earnings_outlier:{row.get('quarter')}:earnings={row.get('earnings')}_vs_rev={row.get('revenue')}"
            )
    if pe is not None and operating_margin is not None:
        try:
            if float(pe) > 0 and float(operating_margin) < -0.2:
                data_quality_flags.append("pe_positive_while_deep_op_loss")
        except (TypeError, ValueError):
            pass
    if fpe is not None:
        try:
            if float(fpe) < 0:
                data_quality_flags.append("forward_pe_negative_meaningless")
        except (TypeError, ValueError):
            pass
    if market_cap and revenue:
        try:
            if float(revenue) > 0 and float(market_cap) / float(revenue) > 30:
                data_quality_flags.append("very_high_ps_ratio")
        except (TypeError, ValueError):
            pass
    if market_cap and price:
        try:
            shares_imp = float(market_cap) / max(float(price), 1e-9)
            if shares_imp > 5e9:
                data_quality_flags.append("implied_share_count_extreme")
        except (TypeError, ValueError):
            pass
    if data_quality_flags:
        data_quality = "suspect"

    return {
        "ticker": ticker,
        "company_name": _get("longName", ticker),
        "sector": _get("sector", "Unknown"),
        "industry": _get("industry", "Unknown"),
        "market_cap": market_cap,
        "market_cap_fmt": _format_large_number(market_cap),
        "pe_ratio": pe,
        "forward_pe": fpe,
        "peg_ratio": _get("pegRatio"),
        "price_to_book": _get("priceToBook"),
        "price_to_sales": _get("priceToSalesTrailing12Months"),
        "revenue": revenue,
        "revenue_fmt": _format_large_number(revenue),
        "revenue_growth": _get("revenueGrowth"),
        "earnings_growth": _get("earningsGrowth"),
        "profit_margin": profit_margin,
        "operating_margin": operating_margin,
        "gross_margin": _get("grossMargins"),
        "roe": _get("returnOnEquity"),
        "debt_to_equity": _get("debtToEquity"),
        "current_ratio": _get("currentRatio"),
        "free_cash_flow": _get("freeCashflow"),
        "fcf_fmt": _format_large_number(_get("freeCashflow")),
        "dividend_yield": _get("dividendYield"),
        "beta": _get("beta"),
        "analyst_target_mean": _get("targetMeanPrice"),
        "analyst_target_high": _get("targetHighPrice"),
        "analyst_target_low": _get("targetLowPrice"),
        "analyst_recommendation": _get("recommendationKey"),
        "recent_earnings": recent_earnings,
        "latest_recommendation": latest_rec,
        "short_ratio": _get("shortRatio"),
        "short_pct_float": _get("shortPercentOfFloat"),
        # Reliability metadata for agent grounding
        "data_quality": data_quality,
        "data_quality_flags": data_quality_flags,
        "reliability": "PROBABLE",  # yfinance fundamentals are not EDGAR-audited
        "source_note": "yfinance; treat SI/analysts/fund as PROBABLE unless EDGAR confirms",
    }


def _format_large_number(n) -> str:
    """Format large numbers: 1.5T, 234.5B, 12.3M"""
    if n is None:
        return "N/A"
    n = float(n)
    if abs(n) >= 1e12:
        return f"${n/1e12:.1f}T"
    elif abs(n) >= 1e9:
        return f"${n/1e9:.1f}B"
    elif abs(n) >= 1e6:
        return f"${n/1e6:.1f}M"
    else:
        return f"${n:,.0f}"


