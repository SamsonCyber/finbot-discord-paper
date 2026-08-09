"""Brief SEC filing labels + linked cite format."""

from __future__ import annotations

from src.agent.filing_summary import (
    brief_filing_summary,
    format_linked_filing,
    parse_items,
)
from src.agent.sec_cite import (
    enforce_sec_citations,
    format_sec_cite_block,
    format_sec_footer,
    harvest_sec_cites,
    reply_has_sec_link,
)


def test_parse_items():
    assert parse_items("2.02,9.01") == ["2.02", "9.01"]
    assert parse_items("1.01, 2.03, 8.01") == ["1.01", "2.03", "8.01"]


def test_earnings_from_items():
    s = brief_filing_summary("8-K", items="2.02,9.01")
    assert "Earnings" in s


def test_debt_from_items():
    s = brief_filing_summary("8-K", items="1.01,2.03,9.01")
    assert "debt" in s.lower() or "notes" in s.lower()


def test_closing_from_text():
    s = brief_filing_summary(
        "8-K",
        items="1.01,2.03,9.01",
        text="The Company announced the closing of the offering of its Senior Notes due 2031.",
    )
    assert "Closing" in s
    assert "debt" in s.lower() or "notes" in s.lower()


def test_pricing_from_text():
    s = brief_filing_summary(
        "8-K",
        text="Pricing of the notes offering was completed at 6.5%.",
    )
    assert "Pricing" in s


def test_senior_notes_launch():
    s = brief_filing_summary(
        "8-K",
        text="The Company launched an offering of senior notes due 2029.",
    )
    assert "Senior Notes" in s or "senior" in s.lower()


def test_material_event_fallback():
    s = brief_filing_summary("8-K", description="8-K", items="8.01,9.01")
    assert "Material event" in s or "other events" in s.lower()


def test_format_linked_always_has_url():
    line = format_linked_filing(
        "8-K",
        "2026-06-26",
        summary="Closing 8-K (debt/notes related)",
        url="https://www.sec.gov/Archives/edgar/data/1/x.htm",
    )
    assert line.startswith("[8-K 2026-06-26 — Closing 8-K (debt/notes related)](")
    assert "sec.gov" in line
    assert "[PROBABLE]" in line


def test_harvest_includes_summary():
    result = {
        "tool": "get_sec_filings",
        "value": {
            "ticker": "TEST",
            "filings": [
                {
                    "form": "8-K",
                    "filed": "2026-06-26",
                    "items": "2.03,9.01",
                    "url": "https://www.sec.gov/Archives/edgar/data/1/a.htm",
                    "description": "8-K",
                }
            ],
        },
    }
    cites = harvest_sec_cites("get_sec_filings", result)
    assert len(cites) == 1
    assert cites[0].get("summary")
    assert "debt" in cites[0]["summary"].lower() or "notes" in cites[0]["summary"].lower()


def test_footer_is_linked():
    cites = [
        {
            "ticker": "X",
            "form": "8-K",
            "filed": "2026-06-23",
            "summary": "Pricing 8-K (notes pricing)",
            "url": "https://www.sec.gov/Archives/edgar/data/1/b.htm",
        }
    ]
    footer = format_sec_footer(cites)
    assert "](https://www.sec.gov" in footer
    assert "Pricing" in footer


def test_enforce_appends_when_form_but_no_link():
    cites = [
        {
            "ticker": "BAC",
            "form": "8-K",
            "filed": "2026-06-26",
            "summary": "Closing 8-K (debt/notes related)",
            "url": "https://www.sec.gov/Archives/edgar/data/1/c.htm",
        }
    ]
    # Form mentioned, no EDGAR link → still append linked footer
    text, appended = enforce_sec_citations(
        "See the 8-K filed 2026-06-26 on the notes close.", cites
    )
    assert appended is True
    assert "sec.gov" in text
    assert "Closing" in text or "8-K" in text


def test_enforce_skips_when_linked():
    cites = [
        {
            "ticker": "BAC",
            "form": "8-K",
            "filed": "2026-06-26",
            "url": "https://www.sec.gov/x",
            "summary": "Debt/notes related 8-K",
        }
    ]
    body = "Notes closed per [8-K 2026-06-26 — Closing](https://www.sec.gov/x) [PROBABLE]."
    text, appended = enforce_sec_citations(body, cites)
    assert appended is False
    assert text == body


def test_cite_block_shows_markdown_links():
    block = format_sec_cite_block(
        [
            {
                "ticker": "NLY",
                "form": "8-K",
                "filed": "2026-06-15",
                "summary": "Material event 8-K",
                "url": "https://www.sec.gov/z",
            }
        ]
    )
    assert "SEC CITE RULE" in block
    assert "](https://www.sec.gov/z)" in block
    assert "markdown link" in block.lower() or "Always include the URL" in block


def test_reply_has_sec_link():
    assert reply_has_sec_link("see https://www.sec.gov/Archives/edgar/data/1/x")
    assert not reply_has_sec_link("see the 8-K last week")
