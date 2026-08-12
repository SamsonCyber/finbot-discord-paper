"""Finviz-style stock heatmap PNGs for Discord.

Squarified treemap (readable tiles, no dead column, no ribbon spam).
Color = 1d % (red/green). Size = market cap (clamped). Nested by sector/theme.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class HeatCell:
    label: str
    size: float
    change_pct: float
    group: str = ""
    sublabel: str = ""


# ── color ────────────────────────────────────────────────────────────


def _change_color(change_pct: float) -> tuple[float, float, float]:
    """Finviz-ish red/green. Near-zero stays dark; full intensity by ±5%."""
    c = max(-5.0, min(5.0, float(change_pct)))
    t = abs(c) / 5.0
    if abs(c) < 0.08:
        return (0.18, 0.20, 0.23)  # flat day = charcoal, not fake green
    if c > 0:
        # muted forest → bright green
        return (
            0.06 + 0.04 * (1 - t),
            0.28 + 0.55 * t,
            0.14 + 0.10 * (1 - t),
        )
    # brick → hot red
    return (
        0.42 + 0.50 * t,
        0.10 + 0.05 * (1 - t),
        0.12 + 0.02 * (1 - t),
    )


def _clamp_sizes(sizes: Sequence[float], max_ratio: float = 6.0) -> list[float]:
    """Sqrt-dampen + floor so mega-caps don't crush midcaps into slivers."""
    pos = [max(float(s), 1.0) ** 0.5 for s in sizes]  # sqrt(mcap) for area
    if not pos:
        return pos
    mx = max(pos)
    floor = mx / max(max_ratio, 1.5)
    return [max(s, floor) for s in pos]


# ── binary-partition treemap (stable squares, no ribbon strips) ───────


def squarify(
    sizes: Sequence[float],
    x: float,
    y: float,
    w: float,
    h: float,
) -> list[tuple[float, float, float, float]]:
    """Treemap rectangles (x, y, w, h). Areas proportional to sizes.

    Binary recursive split along the longer side. Fills the full rect with no
    dead column. Avoids the thin full-width ribbons the classic strip squarify
    produces on long-tailed mcap distributions.
    """
    if not sizes or w <= 0 or h <= 0:
        return []
    vals = [max(float(s), 1e-12) for s in sizes]
    return _binary_split(vals, x, y, w, h)


def _binary_split(
    sizes: list[float],
    x: float,
    y: float,
    w: float,
    h: float,
) -> list[tuple[float, float, float, float]]:
    n = len(sizes)
    if n == 0 or w <= 1e-12 or h <= 1e-12:
        return []
    if n == 1:
        return [(x, y, w, h)]

    total = sum(sizes) or 1.0
    # Split so left area is as close as possible to half (prefix search).
    best_i = 1
    best_err = 1e18
    acc = 0.0
    for i in range(1, n):
        acc += sizes[i - 1]
        err = abs(acc / total - 0.5)
        # Prefer split with ≥1 on each side; mild bias to keep first block small when huge mega-caps
        if err < best_err:
            best_err = err
            best_i = i
    if best_i >= n:
        best_i = n // 2
    left = sizes[:best_i]
    right = sizes[best_i:]
    la = sum(left) or 1e-12
    ra = sum(right) or 1e-12
    frac = la / (la + ra)

    if w >= h:
        lw = w * frac
        return _binary_split(left, x, y, lw, h) + _binary_split(
            right, x + lw, y, w - lw, h
        )
    lh = h * frac
    return _binary_split(left, x, y, w, lh) + _binary_split(
        right, x, y + lh, w, h - lh
    )


def _pack_flat(
    cells: list[HeatCell],
    *,
    x: float = 0.0,
    y: float = 0.0,
    w: float = 1.0,
    h: float = 1.0,
    max_ratio: float = 8.0,
) -> list[tuple[HeatCell, tuple[float, float, float, float]]]:
    if not cells:
        return []
    ordered = sorted(cells, key=lambda c: c.size, reverse=True)
    sizes = _clamp_sizes([c.size for c in ordered], max_ratio=max_ratio)
    boxes = squarify(sizes, x, y, w, h)
    # inset gaps
    gap = 0.004
    out: list[tuple[HeatCell, tuple[float, float, float, float]]] = []
    for cell, (bx, by, bw, bh) in zip(ordered, boxes):
        out.append(
            (
                cell,
                (
                    bx + gap * 0.5,
                    by + gap * 0.5,
                    max(bw - gap, 0.0005),
                    max(bh - gap, 0.0005),
                ),
            )
        )
    return out


def _pack_nested_by_group(
    cells: list[HeatCell],
) -> tuple[
    list[tuple[HeatCell, tuple[float, float, float, float]]],
    list[tuple[str, tuple[float, float, float, float]]],
]:
    """Group by sector/theme: outer squarify, header strip, inner squarify."""
    groups: dict[str, list[HeatCell]] = {}
    for c in cells:
        g = (c.group or "Other").strip() or "Other"
        groups.setdefault(g, []).append(c)

    group_names = sorted(
        groups.keys(),
        key=lambda g: sum(max(c.size, 1.0) for c in groups[g]),
        reverse=True,
    )
    group_sizes = [
        sum(max(c.size, 1.0) for c in groups[g]) for g in group_names
    ]
    outer = squarify(_clamp_sizes(group_sizes, max_ratio=6.0), 0.0, 0.0, 1.0, 1.0)

    tiles: list[tuple[HeatCell, tuple[float, float, float, float]]] = []
    headers: list[tuple[str, tuple[float, float, float, float]]] = []
    g_gap = 0.006
    for name, (gx, gy, gw, gh) in zip(group_names, outer):
        # outer inset
        gx2 = gx + g_gap * 0.5
        gy2 = gy + g_gap * 0.5
        gw2 = max(gw - g_gap, 0.001)
        gh2 = max(gh - g_gap, 0.001)
        # header band (top of group in data coords: high y)
        hdr_h = min(0.028, gh2 * 0.14)
        if gh2 < 0.06:
            hdr_h = min(0.018, gh2 * 0.22)
        headers.append((name, (gx2, gy2 + gh2 - hdr_h, gw2, hdr_h)))
        inner_h = max(gh2 - hdr_h, 0.001)
        kids = groups[name]
        tiles.extend(
            _pack_flat(
                kids,
                x=gx2,
                y=gy2,
                w=gw2,
                h=inner_h,
                max_ratio=6.0,
            )
        )
    return tiles, headers


def _fontsize(rw: float, rh: float, *, fig_w: float = 12.8, fig_h: float = 7.2) -> float:
    """Scale font from tile fraction of figure (readable on Discord)."""
    # approximate points from relative size
    px_h = rh * fig_h * 100  # rough
    px_w = rw * fig_w * 100
    base = min(px_h * 0.22, px_w * 0.14, 22)
    return max(7.0, min(18.0, base))


def _tile_text(
    ax: Any,
    cell: HeatCell,
    rx: float,
    ry: float,
    rw: float,
    rh: float,
    *,
    fig_w: float,
    fig_h: float,
) -> None:
    """Ticker + % when tile is big enough; never draw 'space' spam."""
    if rw < 0.028 or rh < 0.028:
        return
    fs = _fontsize(rw, rh, fig_w=fig_w, fig_h=fig_h)
    chg = float(cell.change_pct)
    sign = "+" if chg >= 0 else ""
    show_pct = rh >= 0.045 and rw >= 0.04
    show_sub = (
        bool(cell.sublabel)
        and rh >= 0.11
        and rw >= 0.10
        and len(cell.sublabel) <= 18
    )

    lines: list[str] = [cell.label]
    if show_pct:
        lines.append(f"{sign}{chg:.1f}%")
    if show_sub:
        lines.insert(0, cell.sublabel[:16])

    # slight outline via path effects if available
    kwargs: dict[str, Any] = dict(
        ha="center",
        va="center",
        color="#f7fafc",
        fontsize=fs,
        fontweight="bold",
        linespacing=1.15,
        family="DejaVu Sans",
    )
    try:
        from matplotlib import patheffects as pe

        kwargs["path_effects"] = [
            pe.withStroke(linewidth=max(1.5, fs * 0.12), foreground="#0a0c10")
        ]
    except Exception:
        pass

    ax.text(rx + rw / 2, ry + rh / 2, "\n".join(lines), **kwargs)


# ── public renderers ──────────────────────────────────────────────────


def render_heatmap_png(
    cells: list[HeatCell],
    *,
    title: str,
    out_path: Path,
    subtitle: str = "",
    width: int = 1400,
    height: int = 820,
    nest_groups: bool | None = None,
    show_group_on_tile: bool | None = None,
) -> Path:
    """Write full-bleed squarified treemap PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import FancyBboxPatch, Rectangle

    if not cells:
        raise ValueError("no cells to render")

    groups = {c.group for c in cells if (c.group or "").strip()}
    if nest_groups is None:
        nest_groups = len(groups) > 1
    if show_group_on_tile is None:
        show_group_on_tile = False

    fig_w, fig_h = width / 100.0, height / 100.0
    bg = "#0a0e13"
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=120, facecolor=bg)
    # title band + full map body (no dead right column)
    ax = fig.add_axes([0.012, 0.04, 0.976, 0.88])
    ax.set_facecolor(bg)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("auto")
    ax.axis("off")

    headers: list[tuple[str, tuple[float, float, float, float]]] = []
    if nest_groups and len(groups) > 1:
        laid, headers = _pack_nested_by_group(cells)
    else:
        laid = _pack_flat(cells)

    # group header strips
    for name, (hx, hy, hw, hh) in headers:
        ax.add_patch(
            Rectangle(
                (hx, hy),
                hw,
                hh,
                facecolor="#141a22",
                edgecolor="#1e2630",
                linewidth=0.6,
                zorder=2,
            )
        )
        if hw >= 0.04 and hh >= 0.012:
            ax.text(
                hx + 0.006,
                hy + hh / 2,
                name[:28],
                ha="left",
                va="center",
                color="#9aa7b8",
                fontsize=max(6.5, min(9.5, hw * 40)),
                fontweight="semibold",
                zorder=3,
                clip_on=True,
            )

    for cell, (rx, ry, rw, rh) in laid:
        color = _change_color(cell.change_pct)
        box = FancyBboxPatch(
            (rx, ry),
            rw,
            rh,
            boxstyle="round,pad=0.0008,rounding_size=0.004",
            facecolor=color,
            edgecolor=bg,
            linewidth=1.4,
            zorder=1,
        )
        ax.add_patch(box)
        _tile_text(ax, cell, rx, ry, rw, rh, fig_w=fig_w, fig_h=fig_h)

    # title
    fig.text(
        0.018,
        0.972,
        title,
        ha="left",
        va="top",
        color="#f0f4f8",
        fontsize=15,
        fontweight="bold",
        family="DejaVu Sans",
    )
    if subtitle:
        fig.text(
            0.018,
            0.935,
            subtitle,
            ha="left",
            va="top",
            color="#7d8a9a",
            fontsize=8.5,
            family="DejaVu Sans",
        )

    # color scale bar (top-right)
    cax = fig.add_axes([0.72, 0.945, 0.20, 0.018])
    cmap = LinearSegmentedColormap.from_list(
        "rg",
        [
            (0.92, 0.18, 0.18),
            (0.18, 0.20, 0.23),
            (0.10, 0.82, 0.38),
        ],
    )
    gradient = [[i / 100.0 for i in range(101)]]
    cax.imshow(gradient, aspect="auto", cmap=cmap, extent=[-5, 5, 0, 1])
    cax.set_yticks([])
    cax.set_xticks([-5, 0, 5])
    cax.set_xticklabels(["−5%", "0", "+5%"], color="#8b95a5", fontsize=7)
    cax.tick_params(length=0, pad=1)
    for sp in cax.spines.values():
        sp.set_visible(False)
    cax.set_facecolor(bg)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    fig.text(
        0.985,
        0.012,
        f"equity-research-agent · {stamp}",
        ha="right",
        va="bottom",
        color="#4a5562",
        fontsize=7.5,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=120)
    plt.close(fig)
    return out_path


def render_sector_bars_png(
    sectors: list[dict[str, Any]],
    *,
    title: str,
    out_path: Path,
    change_key: str = "change_1d",
) -> Path:
    """Horizontal bar card for the 11 GICS sector ETFs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not sectors:
        raise ValueError("no sectors")

    rows = []
    for s in sectors:
        name = s.get("sector") or s.get("name") or "?"
        chg = s.get(change_key)
        if chg is None:
            continue
        rows.append((name, float(chg), s.get("etf") or ""))
    rows.sort(key=lambda r: r[1])

    bg = "#0a0e13"
    fig, ax = plt.subplots(figsize=(12.0, 7.4), dpi=120)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = [_change_color(v) for v in vals]
    y = list(range(len(rows)))
    ax.barh(y, vals, color=colors, edgecolor=bg, height=0.68, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(names, color="#e8ecf1", fontsize=11, fontweight="medium")
    ax.axvline(0, color="#3d4654", linewidth=1.0, zorder=1)
    ax.tick_params(colors="#8b95a5", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#2a3340")
    ax.set_xlabel("% change (1d)", color="#8b95a5", fontsize=10)
    ax.set_title(
        title,
        color="#f0f4f8",
        fontsize=14,
        fontweight="bold",
        pad=12,
        loc="left",
        family="DejaVu Sans",
    )

    lo = min(vals + [0.0])
    hi = max(vals + [0.0])
    span = max(hi - lo, 0.5)
    ax.set_xlim(lo - 0.32 * span, hi + 0.42 * span)
    ax.grid(axis="x", color="#1a222c", linewidth=0.6, zorder=0)

    for i, (_name, v, etf) in enumerate(rows):
        sign = "+" if v >= 0 else ""
        label = f"{sign}{v:.2f}%  {etf}".strip()
        if v >= 0:
            ax.text(
                v + 0.04 * span,
                i,
                label,
                va="center",
                ha="left",
                color="#e8ecf1",
                fontsize=9,
            )
        else:
            ax.text(
                v - 0.04 * span,
                i,
                label,
                va="center",
                ha="right",
                color="#e8ecf1",
                fontsize=9,
            )

    fig.tight_layout(pad=1.15)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=120)
    plt.close(fig)
    return out_path
