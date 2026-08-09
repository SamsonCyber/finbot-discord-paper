"""Pure chart helpers — targets for mutation testing (no network)."""

from __future__ import annotations

from src.agent.chart_tools import (
    _is_chart_image_bytes,
    _is_jpeg_bytes,
    _is_png_bytes,
    is_simple_chart_request,
    normalize_timeframe,
    wants_mtf_chart,
)
from src.analysis.chart_snapshot import (
    attach_source_fields,
    coerce_source_after_fallback,
    is_fallback_source,
    is_tv_source,
    normalize_source,
    source_display_label,
)


def test_normalize_source_maps():
    assert normalize_source("tv") == "tv"
    assert normalize_source("TradingView") == "tv"
    assert normalize_source("remote") == "tv"
    assert normalize_source("matplotlib") == "matplotlib"
    assert normalize_source("mpl") == "matplotlib"
    assert normalize_source("fallback") == "matplotlib"
    assert normalize_source("yfinance") == "matplotlib"
    assert normalize_source("local") == "matplotlib"
    assert normalize_source("backup") == "matplotlib"
    assert normalize_source(None) == "none"
    assert normalize_source("") == "none"
    assert normalize_source("garbage") == "none"


def test_source_display_never_calls_mpl_tv():
    assert "TradingView" not in source_display_label("matplotlib")
    assert "TradingView" in source_display_label("tv")
    assert is_fallback_source("mpl") is True
    assert is_tv_source("remote") is True
    assert is_tv_source("matplotlib") is False


def test_coerce_backup_strips_tv_label():
    assert (
        coerce_source_after_fallback("tv", is_backup=True, used_matplotlib_bytes=False)
        == "matplotlib"
    )
    assert (
        coerce_source_after_fallback("tv", is_backup=False, used_matplotlib_bytes=False)
        == "tv"
    )


def test_attach_source_fields_honest_backup():
    r = attach_source_fields(
        {"source": "tv", "image_ready": True, "note": "matplotlib backup"},
        is_backup=True,
    )
    assert r["source"] == "matplotlib"
    assert r["is_fallback"] is True
    assert "TradingView" not in r["source_label"]


def test_image_magic_png_jpeg_reject():
    png = b"\x89PNG\r\n\x1a\n" + b"x" * 10
    jpeg = b"\xff\xd8\xff" + b"x" * 10
    assert _is_png_bytes(png) is True
    assert _is_jpeg_bytes(jpeg) is True
    assert _is_chart_image_bytes(png) is True
    assert _is_chart_image_bytes(jpeg) is True
    assert _is_chart_image_bytes(b"GIF89a") is False
    assert _is_chart_image_bytes(None) is False
    assert _is_chart_image_bytes(b"") is False
    assert _is_chart_image_bytes(b"\x89PN") is False


def test_timeframe_and_routing_predicates():
    assert normalize_timeframe("1d") == "D"
    assert normalize_timeframe("weekly") == "W"
    assert wants_mtf_chart("mtf") is True
    assert wants_mtf_chart("multi") is True
    assert wants_mtf_chart("") is False
    assert is_simple_chart_request("") is True
    assert is_simple_chart_request("pull") is True
    assert is_simple_chart_request("mtf") is False
    assert is_simple_chart_request("show") is True
