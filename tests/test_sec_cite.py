"""SEC citation harvest + enforce rails."""

from __future__ import annotations

from src.agent.sec_cite import (
    enforce_sec_citations,
    format_sec_cite_block,
    harvest_sec_cites,
    reply_has_sec_citation,
)


def test_harvest_get_sec_filings():
    result = {
        "tool": "get_sec_filings",
        "value": {
            "ticker": "AAPL",
            "filings": [
                {
                    "form": "10-K",
                    "filed": "2025-11-01",
                    "url": "https://www.sec.gov/Archives/edgar/data/1/x.htm",
                    "description": "Annual report",
                }
            ],
        },
    }
    cites = harvest_sec_cites("get_sec_filings", result)
    assert len(cites) == 1
    assert cites[0]["form"] == "10-K"
    assert cites[0]["ticker"] == "AAPL"


def test_harvest_macro_sec_pack():
    result = {
        "value": {
            "theme": "rates",
            "issuers": [
                {
                    "ticker": "JPM",
                    "ok": True,
                    "filings": [
                        {"form": "10-K", "filed": "2026-02-01", "url": "https://www.sec.gov/a"}
                    ],
                    "snippets": ["interest rate risk on NII"],
                }
            ],
        }
    }
    cites = harvest_sec_cites("macro_sec_pack", result)
    assert cites
    assert cites[0]["ticker"] == "JPM"
    assert cites[0].get("snippet")


def test_enforce_appends_when_missing():
    cites = [
        {
            "ticker": "BAC",
            "form": "10-K",
            "filed": "2026-02-25",
            "url": "https://www.sec.gov/x",
        }
    ]
    text, appended = enforce_sec_citations("Banks look fine into the hold.", cites)
    assert appended is True
    assert "10-K" in text
    assert "SEC" in text and "EDGAR" in text


def test_enforce_skips_when_already_cited():
    # Form + live EDGAR link → no footer
    cites = [
        {
            "ticker": "BAC",
            "form": "10-K",
            "filed": "2026-02-25",
            "url": "https://www.sec.gov/Archives/edgar/data/1/x.htm",
        }
    ]
    body = (
        "BAC's [10-K 2026-02-25 — Annual report]"
        "(https://www.sec.gov/Archives/edgar/data/1/x.htm) flags NII risk."
    )
    text, appended = enforce_sec_citations(body, cites)
    assert appended is False
    assert text == body


def test_reply_has_sec_citation():
    assert reply_has_sec_citation("See the 8-K filed last week")
    assert not reply_has_sec_citation("price is up 2%")


def test_format_block():
    block = format_sec_cite_block(
        [{"ticker": "NLY", "form": "10-Q", "filed": "2026-05-01", "url": "https://www.sec.gov/z"}]
    )
    assert "SEC CITE RULE" in block
    assert "NLY" in block
