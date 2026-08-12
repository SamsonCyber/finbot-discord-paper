"""
Annotated Chart Image Generator

Renders professional annotated chart PNGs for Discord embedding.
Uses mplfinance for candlestick charts with our dark theme, then
annotates with support/resistance lines, EMA overlays, and labels.

Each chart includes:
  - Candlestick OHLCV (main panel)
  - EMA 9/20/50 overlays (colored lines)
  - Bollinger Bands (shaded region)
  - Support levels (green dashed horizontal lines)
  - Resistance levels (red dashed horizontal lines)
  - Volume bars (bottom sub-panel)
  - RSI (sub-panel with 30/70 zones)
  - Annotations for key events (broken support, crossovers, etc.)

Returns PNG bytes (io.BytesIO) for Discord file upload.
"""

from __future__ import annotations

import io
import logging

import numpy as np

log = logging.getLogger("chart-image")

# Suppress matplotlib GUI backend
import matplotlib

matplotlib.use('Agg')
# IMPORTANT: do NOT use `pyplot` in this module.
#
# The server calls `generate_chart_from_yfinance` concurrently from multiple
# threads (via `asyncio.to_thread`) whenever the chart-analysis page renders —
# every ticker `<img>` on the grid fires one request and matplotlib's pyplot
# manager is global, non-reentrant state. Under load a few figures collide,
# their subplots disappear, `tight_layout` raises, and the endpoint returns
# 500 — which surfaces in the UI as random tickers (SHMD, REW, LPTH, …)
# showing "Chart unavailable" while the rest render fine.
#
# Using `Figure` directly from matplotlib.figure + `FigureCanvasAgg` keeps
# every render local to its own figure instance and is officially
# thread-safe per matplotlib's own guidance.
from matplotlib.figure import Figure

# ── Dark theme matching the app ───────────────────────────────────────

DARK_THEME = {
    'figure.facecolor': '#000000',
    'axes.facecolor': '#060606',
    'axes.edgecolor': '#1a1a1a',
    'axes.labelcolor': '#808080',
    'text.color': '#d4d4d4',
    'xtick.color': '#404040',
    'ytick.color': '#404040',
    'grid.color': '#1a1a1a',
    'grid.linewidth': 0.5,
}

# Apply the theme once at import time. Previously this was inside
# `generate_chart` and ran for every call, which is both wasteful and
# another race (rcParams is process-global).
matplotlib.rcParams.update(DARK_THEME)

COLORS = {
    'up_candle': '#22c55e',
    'down_candle': '#ef4444',
    'up_volume': '#22c55e40',
    'down_volume': '#ef444440',
    'ema9': '#f59e0b',
    'ema20': '#3b82f6',
    'ema50': '#8b5cf6',
    'bb_fill': '#22c55e10',
    'bb_line': '#22c55e40',
    'support': '#22c55e',
    'resistance': '#ef4444',
    'broken_support': '#ef4444',
    'rsi_line': '#06b6d4',
    'rsi_overbought': '#ef444420',
    'rsi_oversold': '#22c55e20',
    'vwap': '#c9a227',
    'annotation_bg': '#111111e0',
    'annotation_text': '#d4d4d4',
    'gold': '#c9a227',
}


def _ema(data, period):
    """EMA for BB/overlays; RSI uses shared series_math.rsi_series."""
    from src.models.series_math import ema

    return ema(data, period)


def _rsi(closes, period=14):
    """RSI via shared series_math (same zero-loss path as indicator packs)."""
    from src.models.series_math import rsi_series

    return rsi_series(closes, period=period)


def _find_levels(prices, window=5, current=None):
    """Nearest-first swing support/resistance (correct side of price).

    Old code returned the last 4 of sorted levels = highest supports/resistances,
    which painted range extremes instead of the nearest tradeable levels.
    """
    supports, resistances = [], []
    for i in range(window, len(prices) - 1):
        chunk = prices[i - window:i + 1]
        if prices[i] == min(chunk):
            supports.append(float(prices[i]))
        if prices[i] == max(chunk):
            resistances.append(float(prices[i]))

    def _cluster(levels, pct=0.005):
        if not levels:
            return []
        levels = sorted(set(levels))
        clustered = [levels[0]]
        for lv in levels[1:]:
            if abs(lv - clustered[-1]) / max(abs(clustered[-1]), 0.01) > pct:
                clustered.append(lv)
        return clustered

    supports = _cluster(supports)
    resistances = _cluster(resistances)
    ref = float(current) if current is not None else (float(prices[-1]) if len(prices) else None)
    if ref is None or ref <= 0:
        return supports[:4], resistances[:4]

    supports = [s for s in supports if s < ref * 0.999]
    resistances = [r for r in resistances if r > ref * 1.001]
    supports = sorted(supports, key=lambda x: ref - x)[:4]
    resistances = sorted(resistances, key=lambda x: x - ref)[:4]
    return supports, resistances


def generate_chart(
    dates,
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    volumes: list[float],
    ticker: str = "",
    timeframe: str = "Daily",
    annotations: list[dict] | None = None,
    show_ema: bool = True,
    show_bb: bool = True,
    show_rsi: bool = True,
    show_levels: bool = True,
    width: int = 14,
    height: int = 8,
    dpi: int = 150,
) -> io.BytesIO:
    """Generate an annotated chart PNG.

    Args:
        dates: List of datetime objects or date strings
        opens/highs/lows/closes/volumes: OHLCV data
        ticker: Symbol for title
        timeframe: Label (Daily, Weekly, Monthly)
        annotations: Optional list of {"index": int, "text": str, "side": "top"|"bottom"}
        show_*: Toggle overlays
        width/height: Figure size in inches

    Returns:
        io.BytesIO containing the PNG image
    """

    c = np.array(closes, dtype=float)
    h = np.array(highs, dtype=float)
    l = np.array(lows, dtype=float)
    o = np.array(opens, dtype=float)
    v = np.array(volumes, dtype=float)
    n = len(c)

    # Create figure with subplots: main chart + volume + RSI.
    # `Figure(...)` + `fig.subplots(...)` intentionally bypasses pyplot's
    # global figure manager — see the import-time comment.
    fig = Figure(figsize=(width, height), facecolor=DARK_THEME['figure.facecolor'])
    if show_rsi and n >= 15:
        ax_main, ax_vol, ax_rsi = fig.subplots(
            3, 1,
            gridspec_kw={'height_ratios': [5, 1, 1.5], 'hspace': 0.05},
            sharex=True,
        )
    else:
        ax_main, ax_vol = fig.subplots(
            2, 1,
            gridspec_kw={'height_ratios': [5, 1], 'hspace': 0.05},
            sharex=True,
        )
        ax_rsi = None

    x = np.arange(n)

    # ── Candlesticks ──────────────────────────────────────────────
    for i in range(n):
        color = COLORS['up_candle'] if c[i] >= o[i] else COLORS['down_candle']
        # Body
        body_low = min(o[i], c[i])
        body_high = max(o[i], c[i])
        body_h = max(body_high - body_low, (h.max() - l.min()) * 0.001)
        ax_main.bar(i, body_h, bottom=body_low, width=0.6, color=color, edgecolor=color, linewidth=0.5)
        # Wicks
        ax_main.plot([i, i], [l[i], body_low], color=color, linewidth=0.5)
        ax_main.plot([i, i], [body_high, h[i]], color=color, linewidth=0.5)

    # ── EMA overlays ──────────────────────────────────────────────
    if show_ema:
        if n >= 9:
            ema9 = _ema(c, 9)
            ax_main.plot(x, ema9, color=COLORS['ema9'], linewidth=0.8, alpha=0.8, label='EMA 9')
        if n >= 20:
            ema20 = _ema(c, 20)
            ax_main.plot(x, ema20, color=COLORS['ema20'], linewidth=0.8, alpha=0.8, label='EMA 20')
        if n >= 50:
            ema50 = _ema(c, 50)
            ax_main.plot(x, ema50, color=COLORS['ema50'], linewidth=1.0, alpha=0.8, label='EMA 50')

    # ── Bollinger Bands ───────────────────────────────────────────
    if show_bb and n >= 20:
        sma20 = np.convolve(c, np.ones(20) / 20, mode='valid')
        pad = n - len(sma20)
        sma20 = np.concatenate([np.full(pad, np.nan), sma20])
        std20 = np.full(n, np.nan)
        for i in range(19, n):
            std20[i] = np.std(c[i - 19:i + 1])
        bb_upper = sma20 + 2 * std20
        bb_lower = sma20 - 2 * std20
        valid = ~np.isnan(bb_upper)
        ax_main.fill_between(x[valid], bb_lower[valid], bb_upper[valid],
                             color=COLORS['bb_fill'], alpha=0.3)
        ax_main.plot(x[valid], bb_upper[valid], color=COLORS['bb_line'], linewidth=0.5)
        ax_main.plot(x[valid], bb_lower[valid], color=COLORS['bb_line'], linewidth=0.5)

    # ── Support / Resistance ──────────────────────────────────────
    if show_levels:
        current = float(c[-1])
        supports, resistances = _find_levels(c, current=current)

        for s in supports:
            color = COLORS['support']
            ax_main.axhline(y=s, color=color, linewidth=0.7, linestyle='--', alpha=0.6)
            ax_main.text(
                n - 1,
                s,
                f' S ${s:.2f}',
                fontsize=7,
                color=color,
                va='bottom',
                ha='right',
                fontfamily='monospace',
            )

        for r in resistances:
            ax_main.axhline(y=r, color=COLORS['resistance'], linewidth=0.7, linestyle='--', alpha=0.5)
            ax_main.text(n - 1, r, f' R ${r:.2f}', fontsize=7, color=COLORS['resistance'],
                        va='bottom', ha='right', fontfamily='monospace')

    # ── Current price line ────────────────────────────────────────
    ax_main.axhline(y=c[-1], color='#d4d4d4', linewidth=0.5, linestyle=':', alpha=0.4)
    ax_main.text(n + 0.5, c[-1], f'${c[-1]:.2f}', fontsize=8, color='#d4d4d4',
                fontfamily='monospace', fontweight='bold', va='center',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='#111111', edgecolor='#333333', alpha=0.9))

    # ── Custom annotations ────────────────────────────────────────
    if annotations:
        for ann in annotations:
            idx = ann.get("index", 0)
            text = ann.get("text", "")
            side = ann.get("side", "top")
            if 0 <= idx < n:
                y = h[idx] if side == "top" else l[idx]
                offset = (10, 15) if side == "top" else (10, -15)
                ax_main.annotate(
                    text, xy=(idx, y), xytext=offset,
                    textcoords='offset points', fontsize=7, color=COLORS['gold'],
                    fontfamily='monospace', fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color=COLORS['gold'], lw=0.8),
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=COLORS['annotation_bg'],
                             edgecolor=COLORS['gold'], alpha=0.9),
                )

    # ── Title ─────────────────────────────────────────────────────
    change_pct = ((c[-1] / c[0]) - 1) * 100
    change_color = COLORS['up_candle'] if change_pct >= 0 else COLORS['down_candle']
    title = f'{ticker}  •  {timeframe}  •  ${c[-1]:.2f}  ({change_pct:+.1f}%)'
    ax_main.set_title(title, fontsize=11, fontweight='bold', color='#d4d4d4',
                      fontfamily='monospace', loc='left', pad=8)

    # Legend
    if show_ema:
        ax_main.legend(loc='upper left', fontsize=7, framealpha=0.5,
                      facecolor='#111111', edgecolor='#333333', labelcolor='#808080')

    ax_main.set_ylabel('')
    ax_main.tick_params(axis='y', labelsize=8)
    ax_main.grid(True, alpha=0.3)

    # ── Volume bars ───────────────────────────────────────────────
    vol_colors = [COLORS['up_candle'] + '60' if c[i] >= o[i] else COLORS['down_candle'] + '60' for i in range(n)]
    ax_vol.bar(x, v, width=0.6, color=vol_colors)
    ax_vol.set_ylabel('')
    ax_vol.tick_params(axis='y', labelsize=7)
    ax_vol.grid(True, alpha=0.2)
    # Volume label
    ax_vol.text(0.01, 0.85, 'VOL', transform=ax_vol.transAxes, fontsize=7,
               color='#404040', fontfamily='monospace')

    # ── RSI sub-panel ─────────────────────────────────────────────
    if ax_rsi is not None and n >= 15:
        rsi_vals = _rsi(c)
        ax_rsi.plot(x, rsi_vals, color=COLORS['rsi_line'], linewidth=1)
        ax_rsi.axhline(y=70, color='#ef4444', linewidth=0.5, linestyle='--', alpha=0.5)
        ax_rsi.axhline(y=30, color='#22c55e', linewidth=0.5, linestyle='--', alpha=0.5)
        ax_rsi.axhline(y=50, color='#333333', linewidth=0.3, linestyle='-')
        ax_rsi.fill_between(x, 70, 100, color=COLORS['rsi_overbought'], alpha=0.3)
        ax_rsi.fill_between(x, 0, 30, color=COLORS['rsi_oversold'], alpha=0.3)
        ax_rsi.set_ylim(0, 100)
        ax_rsi.set_ylabel('')
        ax_rsi.tick_params(axis='y', labelsize=7)
        ax_rsi.grid(True, alpha=0.2)
        # RSI value label
        last_rsi = rsi_vals[-1]
        rsi_color = '#ef4444' if last_rsi > 70 else '#22c55e' if last_rsi < 30 else '#06b6d4'
        ax_rsi.text(0.01, 0.85, f'RSI {last_rsi:.0f}', transform=ax_rsi.transAxes,
                   fontsize=8, color=rsi_color, fontfamily='monospace', fontweight='bold')

    # X-axis — show every Nth label
    step = max(1, n // 10)
    if dates is not None and len(dates) == n:
        labels = [str(dates[i])[:10] if i % step == 0 else '' for i in range(n)]
        bottom_ax = ax_rsi if ax_rsi is not None else ax_vol
        bottom_ax.set_xticks(x[::step])
        bottom_ax.set_xticklabels([str(dates[i])[:10] for i in range(0, n, step)],
                                  rotation=45, fontsize=7, ha='right')
    else:
        bottom_ax = ax_rsi if ax_rsi is not None else ax_vol
        bottom_ax.tick_params(axis='x', labelsize=7)

    # Branding
    fig.text(0.99, 0.01, 'Raven', fontsize=8, color='#333333',
            ha='right', va='bottom', fontfamily='monospace', style='italic')

    # `fig.tight_layout()` on the OO Figure is self-contained; pyplot's
    # version reaches into global state.
    try:
        fig.tight_layout()
    except Exception:
        # tight_layout can complain about incompatible axes; the figure still
        # renders fine without it.
        pass

    # Save to bytes via the Agg canvas directly — no pyplot involvement.
    # dpi is a measured knob (default 150). Agent path may use 120 for speed.
    use_dpi = int(dpi) if dpi and int(dpi) > 0 else 150
    use_dpi = max(72, min(200, use_dpi))
    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="png",
        dpi=use_dpi,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        edgecolor="none",
    )
    buf.seek(0)
    return buf


def generate_chart_from_yfinance(
    ticker: str,
    period: str = "3mo",
    interval: str = "1d",
    timeframe_label: str = "Daily",
    dpi: int = 150,
) -> io.BytesIO | None:
    """Convenience: fetch data from yfinance and generate chart."""
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period, interval=interval)
        if hist.empty or len(hist) < 5:
            return None

        dates = [d.strftime('%Y-%m-%d') for d in hist.index]

        return generate_chart(
            dates=dates,
            opens=hist['Open'].tolist(),
            highs=hist['High'].tolist(),
            lows=hist['Low'].tolist(),
            closes=hist['Close'].tolist(),
            volumes=hist['Volume'].tolist(),
            ticker=ticker,
            timeframe=timeframe_label,
            dpi=dpi,
        )
    except Exception as e:
        log.warning("Chart generation failed for %s: %s", ticker, e)
        return None
