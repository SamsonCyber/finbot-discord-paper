"""Market / theme heatmap data + PNG for agent tools.

Modes:
  market  — GICS sector + top S&P treemap (SectorTracker)
  sectors — 11 GICS sector ETF bar heatmap only
  themes  — watchlists.yaml theme buckets (RH-style book groups)
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("equity_research.heatmap")

_WATCHLIST_CANDIDATES = (
    # Prod CT layout
    Path("/opt/finbot/skills/watchlists.yaml"),
    Path("{AGENT_ROOT}/data/watchlists.yaml"),
    # Dev / agent homes
    Path.home() / ".claude" / "skills" / "watchlists.yaml",
    Path.home() / ".grok" / "skills" / "watchlists.yaml",
)


def _run_async(coro):
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


def _charts_dir() -> Path:
    from src.agent.chart_tools import chart_dir

    return chart_dir()


def load_watchlist_themes(path: Path | None = None) -> dict[str, list[str]]:
    """Load theme -> tickers from watchlists.yaml."""
    import yaml

    paths = [path] if path else list(_WATCHLIST_CANDIDATES)
    for p in paths:
        if p is None or not p.is_file():
            continue
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except Exception as e:
            log.warning("watchlist read failed %s: %s", p, e)
            continue
        themes = data.get("themes") or {}
        out: dict[str, list[str]] = {}
        if not isinstance(themes, dict):
            continue
        for name, tickers in themes.items():
            if not isinstance(tickers, list):
                continue
            cleaned = []
            for t in tickers:
                s = str(t).strip().upper()
                if s and s not in cleaned:
                    cleaned.append(s)
            if cleaned:
                out[str(name)] = cleaned
        if out:
            return out
    return {}


def list_theme_names() -> list[str]:
    return sorted(load_watchlist_themes().keys())


def _snapshot_change(symbol: str) -> dict[str, Any] | None:
    """1d change + market cap via yfinance (blocking)."""
    try:
        import yfinance as yf

        tk = yf.Ticker(symbol)
        info = tk.info or {}
        hist = tk.history(period="5d")
        if hist is None or hist.empty or len(hist) < 2:
            return None
        closes = hist["Close"].dropna().tolist()
        if len(closes) < 2:
            return None
        change_pct = round((closes[-1] - closes[-2]) / closes[-2] * 100, 2)
        mcap = float(info.get("marketCap") or 0) or abs(closes[-1]) * 1e6
        return {
            "symbol": symbol.upper(),
            "change_pct": change_pct,
            "market_cap": mcap,
            "price": float(closes[-1]),
        }
    except Exception as e:
        log.debug("snapshot failed %s: %s", symbol, e)
        return None


def _fetch_theme_cells(
    themes: dict[str, list[str]],
    *,
    theme_filter: str | None = None,
    max_per_theme: int = 12,
) -> list[Any]:
    from src.analysis.heatmap_render import HeatCell

    selected = themes
    if theme_filter:
        key = theme_filter.strip().lower().replace(" ", "_").replace("-", "_")
        # fuzzy match
        match = None
        for name in themes:
            if name.lower() == key or key in name.lower():
                match = name
                break
        if not match:
            return []
        selected = {match: themes[match]}

    cells: list[HeatCell] = []
    for theme, tickers in selected.items():
        for sym in tickers[:max_per_theme]:
            snap = _snapshot_change(sym)
            if not snap:
                continue
            cells.append(
                HeatCell(
                    label=snap["symbol"],
                    size=max(snap["market_cap"], 1.0),
                    change_pct=snap["change_pct"],
                    group=theme.replace("_", " "),
                )
            )
    return cells


def build_market_heatmap(
    *,
    n: int = 40,
    style: str = "treemap",
) -> dict[str, Any]:
    """GICS / S&P market heatmap PNG + summary rows."""
    from src.analysis.heatmap_render import HeatCell, render_heatmap_png, render_sector_bars_png
    from src.feeds.sector_tracker import SECTOR_ETFS, SectorTracker

    tracker = SectorTracker()
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())

    if style in ("sectors", "sector", "bars"):
        perf = _run_async(tracker.get_sector_performance())
        rows = []
        for sector, etf in SECTOR_ETFS.items():
            data = perf.get(sector) or {}
            rows.append(
                {
                    "sector": sector,
                    "etf": etf,
                    "change_1d": data.get("change_1d"),
                    "change_1w": data.get("change_1w"),
                }
            )
        path = _charts_dir() / f"heatmap_sectors_{ts}.png"
        render_sector_bars_png(
            rows,
            title="GICS sector heatmap (1d)",
            out_path=path,
            change_key="change_1d",
        )
        leaders = sorted(
            [r for r in rows if r.get("change_1d") is not None],
            key=lambda r: r["change_1d"],
            reverse=True,
        )
        return {
            "mode": "sectors",
            "image_path": str(path),
            "image_ready": path.is_file() and path.stat().st_size > 100,
            "source": "yfinance:sector_etfs",
            "title": "GICS sector heatmap (1d)",
            "strongest": leaders[:3] if leaders else [],
            "weakest": list(reversed(leaders[-3:])) if leaders else [],
            "rotation_signal": perf.get("rotation_signal"),
            "n_cells": len(rows),
        }

    # treemap of top S&P names by sector
    heat = _run_async(tracker.get_market_heatmap(n=n))
    cells = [
        HeatCell(
            label=h["symbol"],
            size=float(h.get("market_cap") or 1),
            change_pct=float(h.get("change_pct") or 0),
            group=str(h.get("sector") or ""),
            sublabel=str(h.get("name") or ""),
        )
        for h in heat
        if h.get("symbol")
    ]
    if not cells:
        return {
            "mode": "market",
            "image_ready": False,
            "error": "no heatmap cells (quote fetch empty)",
            "source": "yfinance:sp500_top",
        }
    path = _charts_dir() / f"heatmap_market_{ts}.png"
    render_heatmap_png(
        cells,
        title="US market heatmap (S&P heavyweights)",
        subtitle="Tile size ~ sqrt(mcap) · Color = 1-day % · Nested by GICS sector",
        out_path=path,
        nest_groups=True,
        show_group_on_tile=False,
    )
    leaders = sorted(cells, key=lambda c: c.change_pct, reverse=True)
    return {
        "mode": "market",
        "image_path": str(path),
        "image_ready": path.is_file() and path.stat().st_size > 100,
        "source": "yfinance:sp500_top",
        "title": "US market heatmap",
        "n_cells": len(cells),
        "leaders": [
            {"symbol": c.label, "change_pct": c.change_pct, "sector": c.group}
            for c in leaders[:5]
        ],
        "laggards": [
            {"symbol": c.label, "change_pct": c.change_pct, "sector": c.group}
            for c in leaders[-5:]
        ],
    }


def build_theme_heatmap(
    *,
    theme: str = "",
    max_per_theme: int = 10,
) -> dict[str, Any]:
    """Watchlist theme treemap (your RH-style book groups)."""
    from src.analysis.heatmap_render import render_heatmap_png

    themes = load_watchlist_themes()
    if not themes:
        return {
            "mode": "themes",
            "image_ready": False,
            "error": "no themes in watchlists.yaml",
            "themes_available": [],
            "source": "watchlists.yaml",
        }

    cells = _fetch_theme_cells(
        themes,
        theme_filter=theme or None,
        max_per_theme=max_per_theme,
    )
    if not cells:
        return {
            "mode": "themes",
            "image_ready": False,
            "error": f"no quote cells for theme={theme or 'all'}",
            "themes_available": sorted(themes.keys()),
            "source": "watchlists.yaml+yfinance",
        }

    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    label = theme.strip() if theme else "all themes"
    path = _charts_dir() / f"heatmap_themes_{ts}.png"
    # Single theme: flat tiles, no "space" spam on every cell.
    multi = (not theme) or (len({c.group for c in cells if c.group}) > 1)
    render_heatmap_png(
        cells,
        title=f"Book theme heatmap — {label}",
        subtitle="Universe: watchlists.yaml · Size ~ sqrt(mcap) · Color = 1d %",
        out_path=path,
        nest_groups=multi,
        show_group_on_tile=False,
    )
    leaders = sorted(cells, key=lambda c: c.change_pct, reverse=True)
    return {
        "mode": "themes",
        "theme": theme or "all",
        "image_path": str(path),
        "image_ready": path.is_file() and path.stat().st_size > 100,
        "source": "watchlists.yaml+yfinance",
        "title": f"Book theme heatmap — {label}",
        "n_cells": len(cells),
        "themes_available": sorted(themes.keys()),
        "leaders": [
            {"symbol": c.label, "change_pct": c.change_pct, "theme": c.group}
            for c in leaders[:8]
        ],
        "laggards": [
            {"symbol": c.label, "change_pct": c.change_pct, "theme": c.group}
            for c in leaders[-5:]
        ],
    }


def build_heatmap(
    mode: str = "market",
    *,
    theme: str = "",
    n: int = 40,
    style: str = "treemap",
) -> dict[str, Any]:
    """Unified entry: mode = market | sectors | themes."""
    m = (mode or "market").strip().lower()
    if m in ("theme", "themes", "book", "watchlist"):
        return build_theme_heatmap(theme=theme, max_per_theme=10)
    if m in ("sectors", "sector", "gics"):
        return build_market_heatmap(n=n, style="sectors")
    return build_market_heatmap(n=n, style=style)
