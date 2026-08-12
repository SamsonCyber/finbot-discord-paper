"""Price grounding must not shred SEC/chart English into (price not live-pulled)."""

from __future__ import annotations

from src.agent.price_grounding import (
    enforce_price_grounding,
    tickers_with_price_from_tools,
)


def test_sec_form_and_date_prose_not_stripped():
    text = (
        "SEC filings (recent 8-Ks — ALL 07):\n"
        "8-K 2026-07-30 — FORM 4 (President sold shares) [PROBABLE],\n"
        "8-K 2026-07-29 — FORM 4 (new reporting person) [PROBABLE],\n"
        "8-K 2026-07-25 — FORM 4 (President disposed OF 12770 shares) [PROBABLE]"
    )
    safe, claims = enforce_price_grounding(text, used_tools=[])
    assert "price not live-pulled" not in safe, safe
    assert claims == []


def test_at_up_down_english_not_tickers():
    text = "**ASTS — Daily (D) chart** at 63.52 (UP 7.70% today)"
    safe, claims = enforce_price_grounding(text, used_tools=[])
    assert "price not live-pulled" not in safe, safe
    assert claims == []


def test_real_ungrounded_dollar_claim_is_flagged():
    text = "I like NVDA @ $999.00 into the print."
    safe, claims = enforce_price_grounding(text, used_tools=[])
    assert claims
    assert any(t == "NVDA" for t, _, _ in claims)
    assert "price not live-pulled" in safe


def test_chart_tool_grounds_ticker():
    tools = [
        {
            "name": "chart_tv",
            "arguments": {"ticker": "ASTS", "timeframe": "D"},
            "value": {"ticker": "ASTS", "image_ready": True, "source": "tv"},
        }
    ]
    assert "ASTS" in tickers_with_price_from_tools(tools)
    text = "ASTS @ $63.52 is the print."
    safe, claims = enforce_price_grounding(text, used_tools=tools)
    assert claims == []
    assert "63.52" in safe
    assert "price not live-pulled" not in safe


def test_chart_alias_in_price_tools():
    tools = [{"name": "chart", "arguments": {"ticker": "ONDS"}}]
    assert "ONDS" in tickers_with_price_from_tools(tools)


def test_dollar_required_for_space_claim():
    text = "NVDA 150 is my PT style note without dollar."
    _safe, claims = enforce_price_grounding(text, used_tools=[])
    assert claims == []
    text2 = "NVDA $150 is my PT."
    _s2, claims2 = enforce_price_grounding(text2, used_tools=[])
    assert any(t == "NVDA" for t, _, _ in claims2)


def test_large_bare_integer_is_share_count_not_price():
    # 50k without $ reads as shares (FORM 4 copy), never a price claim.
    text = "President disposed OF 50000 shares of ASTS (FORM 4)."
    _safe, claims = enforce_price_grounding(text, used_tools=[])
    assert claims == []
    # Same magnitude WITH $ is a real ungrounded price.
    text2 = "ASTS $50000 is the offering price."
    _s2, claims2 = enforce_price_grounding(text2, used_tools=[])
    assert any(t == "ASTS" for t, _, _ in claims2)
