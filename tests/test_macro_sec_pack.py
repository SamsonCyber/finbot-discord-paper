"""macro_sec_pack: intent routing + pure aggregate (no live EDGAR)."""

from __future__ import annotations

from src.agent.intent import (
    RESEARCH,
    SEC_CLAIM,
    allowlist_for_path,
    classify_intent,
    is_macro_rates_text,
)
from src.agent.macro_sec import (
    build_macro_sec_pack,
    default_universe,
    extract_rate_snippets,
    format_macro_sec_block,
    normalize_theme,
)


def test_normalize_theme_aliases():
    assert normalize_theme("fed") == "rates"
    assert normalize_theme("housing") == "housing"
    assert normalize_theme("weird") == "rates"


def test_default_universe_capped():
    u = default_universe("rates", max_n=4)
    assert len(u) == 4
    assert "JPM" in u or "BAC" in u


def test_extract_rate_snippets():
    text = (
        "Blah blah. Changes in prevailing interest rates could decrease our NII "
        "and hurt capital ratios. More filler after the risk language."
    )
    snips = extract_rate_snippets(text, max_snips=2)
    assert snips
    assert "interest rates" in snips[0].lower() or "nii" in snips[0].lower()


def test_build_pack_with_mock_fetch():
    def fetch_filings(tk: str, limit: int, form_types: str):
        return {
            "value": {
                "ticker": tk,
                "company": f"{tk} Inc",
                "cik": "0000000001",
                "filings": [
                    {
                        "form": "10-K",
                        "filed": "2026-02-15",
                        "description": "Annual report",
                        "url": (
                            "https://www.sec.gov/Archives/edgar/data/"
                            f"1/0001/{tk.lower()}-20251231.htm"
                        ),
                        "accession": "0001",
                    }
                ],
            }
        }

    def fetch_body(url: str, max_chars: int):
        return {
            "ok": True,
            "text": (
                "Risk Factors. Our business activities expose us to interest rate risk. "
                "Rising interest rates may reduce net interest income."
            ),
            "url": url,
        }

    pack = build_macro_sec_pack(
        theme="rates",
        tickers=["JPM", "NLY"],
        max_tickers=2,
        include_snippets=True,
        fetch_filings=fetch_filings,
        fetch_body=fetch_body,
    )
    assert pack["ok"] is True
    assert pack["issuer_ok"] == 2
    assert pack["snippet_count"] >= 1
    block = format_macro_sec_block(pack)
    assert "MACRO SEC PREFETCH" in block
    assert "JPM" in block or "NLY" in block


def test_macro_rates_detects_fed_and_filings():
    assert is_macro_rates_text("will the fed hike")
    assert is_macro_rates_text("are there any sec filings relevant to the feds raising rates")
    assert is_macro_rates_text("what is the macro backdrop")
    assert not is_macro_rates_text("gm")
    assert not is_macro_rates_text("chart NVDA")


def test_filings_plus_rates_routes_macro_fed_not_sec_claim():
    intent = classify_intent("are there any sec filings relevant to the feds raising rates")
    assert intent.kind == RESEARCH
    assert intent.path == "macro_fed"
    allow = set(intent.tool_allowlist or [])
    assert "macro_sec_pack" in allow
    assert "get_macro_context" in allow


def test_ticker_filing_claim_still_sec_claim():
    intent = classify_intent("does the 10-K support revenue growth for AAPL")
    assert intent.kind == SEC_CLAIM
    assert intent.path == "sec_claim"


def test_macro_fed_path_includes_macro_sec_pack():
    allow = allowlist_for_path("macro_fed")
    assert "macro_sec_pack" in allow
    assert "get_macro_context" in allow


def test_tool_registered():
    from src.agent.tools import ToolRegistry

    reg = ToolRegistry()
    names = set(reg.names(is_owner=True))
    assert "macro_sec_pack" in names
    # friends can call it too
    assert "macro_sec_pack" in set(reg.names(is_owner=False))
