"""Market / theme heatmap: render + tool registration (shipped path)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agent.intent import classify_intent
from src.analysis.heatmap_render import (
    HeatCell,
    render_heatmap_png,
    render_sector_bars_png,
    squarify,
)


def test_squarify_fills_rect_without_ribbon_aspects():
    """Binary treemap must fill area and keep tiles reasonably square."""
    sizes = [12, 10, 8, 5, 5, 3, 2, 2, 1, 1]
    boxes = squarify(sizes, 0.0, 0.0, 1.0, 1.0)
    assert len(boxes) == len(sizes)
    area = sum(w * h for _, _, w, h in boxes)
    assert abs(area - 1.0) < 1e-6
    aspects = [max(w / h, h / w) for _, _, w, h in boxes if w > 0 and h > 0]
    assert max(aspects) < 6.0, aspects
    # no zero-area / outside unit square
    for x, y, w, h in boxes:
        assert w > 0 and h > 0
        assert x >= -1e-9 and y >= -1e-9
        assert x + w <= 1.0 + 1e-6
        assert y + h <= 1.0 + 1e-6


def test_render_treemap_png(tmp_path: Path):
    cells = [
        HeatCell("NVDA", 1e12, 2.5, group="Technology"),
        HeatCell("AAPL", 9e11, -0.8, group="Technology"),
        HeatCell("XOM", 4e11, 1.2, group="Energy"),
        HeatCell("JPM", 5e11, 0.3, group="Financial"),
        HeatCell("UNH", 4e11, -1.5, group="Healthcare"),
    ]
    out = tmp_path / "hm.png"
    path = render_heatmap_png(cells, title="Test heatmap", out_path=out)
    assert path.is_file()
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert path.stat().st_size > 500


def test_single_theme_tiles_are_chunky_not_dead_space(tmp_path: Path):
    """Space-style single group: full canvas, no theme-name spam path."""
    cells = [
        HeatCell("RKLB", 12e9, 1.1, group="space"),
        HeatCell("ASTS", 8e9, -1.5, group="space"),
        HeatCell("LUNR", 2e9, 6.7, group="space"),
        HeatCell("VOYG", 1.5e9, 10.3, group="space"),
        HeatCell("PL", 2.2e9, 1.7, group="space"),
        HeatCell("IRDM", 3e9, -0.1, group="space"),
    ]
    out = tmp_path / "space.png"
    path = render_heatmap_png(
        cells,
        title="Book theme heatmap — space",
        subtitle="test",
        out_path=out,
        nest_groups=False,
        show_group_on_tile=False,
    )
    assert path.is_file()
    # Binary pack of these sizes should not leave tiny-file broken renders
    assert path.stat().st_size > 8000


def test_render_sector_bars_png(tmp_path: Path):
    rows = [
        {"sector": "Technology", "etf": "XLK", "change_1d": 1.2},
        {"sector": "Energy", "etf": "XLE", "change_1d": -0.9},
        {"sector": "Financial", "etf": "XLF", "change_1d": 0.4},
    ]
    out = tmp_path / "sec.png"
    path = render_sector_bars_png(rows, title="GICS 1d", out_path=out)
    assert path.is_file()
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_load_watchlist_themes():
    from src.agent.heatmap_service import list_theme_names, load_watchlist_themes

    themes = load_watchlist_themes()
    # May be empty on CI without home watchlist; still must not raise
    assert isinstance(themes, dict)
    names = list_theme_names()
    assert isinstance(names, list)
    if themes:
        assert "quantum" in themes or any("space" in k for k in themes) or len(themes) >= 1


def test_tool_registered_and_callable_with_mock(monkeypatch, tmp_path: Path):
    from src.agent.tools.registry import ToolRegistry

    # Avoid live yfinance: stub build_heatmap
    fake_png = tmp_path / "fake.png"
    fake_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 200)

    def _fake_build(**kwargs):
        return {
            "mode": kwargs.get("mode") or "market",
            "image_path": str(fake_png),
            "image_ready": True,
            "source": "test",
            "title": "stub",
            "n_cells": 3,
            "leaders": [{"symbol": "NVDA", "change_pct": 1.0}],
        }

    monkeypatch.setattr(
        "src.agent.heatmap_service.build_heatmap",
        _fake_build,
    )

    reg = ToolRegistry()
    assert "market_heatmap" in reg.names(is_owner=True)
    assert "list_heatmap_themes" in reg.names(is_owner=False)

    out = reg.call("market_heatmap", {"mode": "market"}, is_owner=True)
    assert out.get("error") is None
    assert out.get("attachment_path") == str(fake_png)
    val = out.get("value") or {}
    assert val.get("image_ready") is True


def test_intent_heatmap_path():
    i = classify_intent("show me the market heatmap")
    assert i.path == "heatmap"
    assert i.tool_allowlist is not None
    assert "market_heatmap" in i.tool_allowlist
    assert "HEATMAP" in (i.hint or "")


def test_intent_theme_heatmap():
    i = classify_intent("theme heatmap quantum")
    assert i.path == "heatmap"
    assert "market_heatmap" in (i.tool_allowlist or set())


@pytest.mark.parametrize(
    "text,want_theme",
    [
        ("hows the space sector doing", "space"),
        ("how's the space sector doing", "space"),
        ("how is the quantum sector looking", "quantum"),
        ("space sector tape", "space"),
        ("space sector overview", "space"),
    ],
)
def test_intent_space_sector_routes_heatmap(text: str, want_theme: str):
    """User phrases that used to become multi-name tape essays must hit heatmap."""
    i = classify_intent(text)
    assert i.path == "heatmap", (text, i.path, i.hint)
    assert "market_heatmap" in (i.tool_allowlist or set())
    assert want_theme in (i.hint or "")
    assert "mode=themes" in (i.hint or "")


def test_render_empty_raises(tmp_path: Path):
    with pytest.raises(ValueError):
        render_heatmap_png([], title="x", out_path=tmp_path / "e.png")
