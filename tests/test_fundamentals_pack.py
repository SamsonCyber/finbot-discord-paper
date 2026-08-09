"""Unit tests for company fundamentals pack + Discord chunk safety."""

from __future__ import annotations

from src.analysis.fundamentals_pack import (
    build_ratio_pack,
    dual_balance_sheet_section,
    extract_customer_concentration,
    fmt_money,
    format_company_discord_sections,
)
from src.gateway.delivery import (
    DISCORD_HARD_LIMIT,
    DISCORD_MSG_LIMIT,
    chunk_text,
    enforce_discord_len,
)


def test_fmt_money_scales():
    assert fmt_money(1.5e12).endswith("T")
    assert fmt_money(2.3e9).endswith("B")
    assert fmt_money(4.5e6).endswith("M")


def test_build_ratio_pack_from_info():
    info = {
        "totalRevenue": 100_000_000_000,
        "grossProfits": 40_000_000_000,
        "grossMargins": 0.4,
        "operatingMargins": 0.25,
        "profitMargins": 0.2,
        "freeCashflow": 15_000_000_000,
        "operatingCashflow": 20_000_000_000,
        "totalDebt": 50_000_000_000,
        "totalCash": 30_000_000_000,
        "ebitda": 30_000_000_000,
        "debtToEquity": 80.0,
        "currentRatio": 1.2,
        "revenueGrowth": 0.1,
        "earningsGrowth": 0.12,
    }
    stmts = {
        "balance_sheet": {
            "cash": 30_000_000_000,
            "total_assets": 200_000_000_000,
            "total_liabilities": 120_000_000_000,
            "stockholders_equity": 80_000_000_000,
            "total_debt": 50_000_000_000,
            "net_debt": 20_000_000_000,
            "current_assets": 60_000_000_000,
            "current_liabilities": 50_000_000_000,
            "working_capital": 10_000_000_000,
            "long_term_debt": 40_000_000_000,
        },
        "revenue_yoy": 0.1,
        "fcf_yoy": 0.05,
        "gross_profit": 40_000_000_000,
        "fcf_stmt": 15_000_000_000,
        "ocf_stmt": 20_000_000_000,
        "capex_stmt": -5_000_000_000,
        "ebitda_stmt": 30_000_000_000,
    }
    r = build_ratio_pack(info, stmts)
    assert r["revenue"] == 100_000_000_000
    assert r["gross_margin"] == 0.4
    assert r["free_cash_flow"] == 15_000_000_000
    assert r["net_debt"] is not None
    assert r["debt_to_equity_ratio"] is not None
    assert abs(r["debt_to_equity_ratio"] - 0.8) < 1e-6
    dual = dual_balance_sheet_section(r)
    assert dual["technical"]
    assert dual["plain_text"]
    block = format_company_discord_sections(r, company_name="TestCo")
    assert "Balance sheet" in block
    assert "P&L" in block or "cash flow" in block.lower()


def test_customer_concentration_extract():
    # Simulate XBRL junk head + real language deep in the body
    junk = "ixbrl iso4217:usd false 0000320193 " * 200
    text = (
        junk + "Item 1A. Risk Factors. Customer concentration. "
        "Our largest customer accounted for approximately 22% of our net sales "
        "for the year ended December 31, 2024. "
        "No other customer accounted for more than 10% of revenue."
    )
    out = extract_customer_concentration(text)
    assert out["found"] is True
    assert out.get("max_pct") is not None
    assert out["max_pct"] >= 10
    assert out["hits"]


def test_customer_concentration_no_customer_over():
    text = (
        "No single customer accounted for more than 10% of our consolidated net sales "
        "during fiscal 2024."
    )
    out = extract_customer_concentration(text)
    assert out["found"] is True
    assert any(h.get("pct") == 10 for h in out.get("hits") or []) or out.get("max_pct") == 10


def test_chunk_text_never_exceeds_limit():
    blob = ("Section alpha.\n\n" + ("word " * 200) + "\n\n") * 20
    chunks = chunk_text(blob, limit=DISCORD_MSG_LIMIT)
    assert chunks
    assert all(len(c) <= DISCORD_MSG_LIMIT for c in chunks)
    assert all(len(c) <= DISCORD_HARD_LIMIT for c in chunks)
    joined = "".join(chunks)
    assert len(joined) >= len(blob) * 0.9


def test_enforce_discord_len_hard_cap():
    s = "x" * 5000
    out = enforce_discord_len(s, 1900)
    assert len(out) <= 1900
    assert len(out) <= DISCORD_HARD_LIMIT


def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text("   ") == []
