"""
Rich TUI Dashboard — Terminal Market Maker Display

Inspired by @zostaff's terminal screenshot:
- Positions panel (P&L, Sharpe, win rate, VPIN saves)
- Order book with depth
- Toxicity metrics (VPIN, Kyle's λ, informed %)
- P&L distribution histogram
- Recent transactions

Uses Rich Live display for real-time updates.
"""

import numpy as np
from rich.console import Console
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.live import Live
from rich.align import Align
from rich import box


# Color scheme matching zostaff's dark terminal aesthetic
COLORS = {
    "title": "bold bright_green",
    "header": "bold cyan",
    "positive": "bright_green",
    "negative": "bright_red",
    "neutral": "white",
    "dim": "bright_black",
    "warn": "bright_yellow",
    "danger": "bold bright_red",
    "accent": "bright_cyan",
    "muted": "grey70",
}


def _color_pnl(value: float) -> str:
    """Color-code a P&L value."""
    if value > 0:
        return f"[{COLORS['positive']}]+${value:,.2f}[/]"
    elif value < 0:
        return f"[{COLORS['negative']}]-${abs(value):,.2f}[/]"
    else:
        return f"[{COLORS['neutral']}]$0.00[/]"


def _color_vpin(vpin: float, alert: str) -> str:
    """Color-code VPIN based on alert level."""
    if alert == "DANGER":
        return f"[{COLORS['danger']}]{vpin:.4f} !!![/]"
    elif alert == "ELEVATED":
        return f"[{COLORS['warn']}]{vpin:.4f}[/]"
    else:
        return f"[{COLORS['positive']}]{vpin:.4f}[/]"


def build_positions_panel(state) -> Panel:
    """Top panel: aggregate performance stats."""
    grid = Table.grid(padding=(0, 3))
    grid.add_column(justify="center", min_width=18)
    grid.add_column(justify="center", min_width=18)
    grid.add_column(justify="center", min_width=14)
    grid.add_column(justify="center", min_width=14)

    grid.add_row(
        f"[{COLORS['muted']}]AVG P&L / SESSION[/]",
        f"[{COLORS['muted']}]SHARPE RATIO[/]",
        f"[{COLORS['muted']}]WIN RATE[/]",
        f"[{COLORS['muted']}]VPIN SAVES[/]",
    )
    grid.add_row(
        _color_pnl(state.avg_pnl),
        f"[{COLORS['accent']}]{state.sharpe:.2f}[/]",
        f"[{COLORS['accent']}]{state.win_rate * 100:.0f}%[/]",
        f"[{COLORS['accent']}]{state.total_vpin_saves}[/]",
    )

    # Second row: current session
    grid2 = Table.grid(padding=(0, 3))
    grid2.add_column(justify="center", min_width=18)
    grid2.add_column(justify="center", min_width=22)
    grid2.add_column(justify="center", min_width=18)

    grid2.add_row(
        f"[{COLORS['muted']}]Inventory:[/] [{COLORS['accent']}]{state.inventory:+.0f}[/]",
        f"[{COLORS['muted']}]Session P&L:[/] {_color_pnl(state.session_pnl)}",
        f"[{COLORS['muted']}]Max DD:[/] [{COLORS['negative']}]${state.max_drawdown:.2f}[/]",
    )

    content = Text()
    content.append("\n")

    return Panel(
        Align.center(
            Text.from_markup(
                f"  [{COLORS['muted']}]AVG P&L / SESSION[/]    "
                f"[{COLORS['muted']}]SHARPE RATIO[/]    "
                f"[{COLORS['muted']}]WIN RATE[/]    "
                f"[{COLORS['muted']}]VPIN SAVES[/]\n"
                f"  {_color_pnl(state.avg_pnl)}              "
                f"[{COLORS['accent']}]{state.sharpe:.2f}[/]              "
                f"[{COLORS['accent']}]{state.win_rate * 100:.0f}%[/]         "
                f"[{COLORS['accent']}]{state.total_vpin_saves}[/]\n\n"
                f"  [{COLORS['muted']}]Inventory:[/] [{COLORS['accent']}]{state.inventory:+.0f}[/]    "
                f"[{COLORS['muted']}]Session P&L:[/] {_color_pnl(state.session_pnl)}    "
                f"[{COLORS['muted']}]Max DD:[/] [{COLORS['negative']}]${state.max_drawdown:.2f}[/]    "
                f"[{COLORS['muted']}]Session:[/] [{COLORS['accent']}]{state.completed_sessions}[/]"
            )
        ),
        title=f"[{COLORS['header']}] POSITIONS [/]",
        border_style="bright_green",
        box=box.HEAVY,
    )


def build_orderbook_panel(state) -> Panel:
    """Order book display with price levels and depth."""
    table = Table(
        box=None,
        show_header=True,
        header_style=COLORS['muted'],
        padding=(0, 1),
    )
    table.add_column("PRICE", justify="right", min_width=10)
    table.add_column("SIZE", justify="right", min_width=6)
    table.add_column("DEPTH", justify="right", min_width=6)

    book = state.book
    if book:
        # Asks (top, reversed so lowest ask is closest to mid)
        for level in reversed(book.asks[:6]):
            style = COLORS['danger'] if level.is_ours else COLORS['negative']
            marker = " <" if level.is_ours else ""
            table.add_row(
                f"[{style}]{level.price:.4f}[/]",
                f"[{style}]{level.size}[/]",
                f"[{COLORS['dim']}]{level.cumulative_depth}[/]",
            )

        # Mid separator
        table.add_row(
            f"[{COLORS['accent']}]--- mid: ${book.mid:.4f} ---[/]",
            "", "",
        )

        # Bids
        for level in book.bids[:6]:
            style = COLORS['title'] if level.is_ours else COLORS['positive']
            table.add_row(
                f"[{style}]{level.price:.4f}[/]",
                f"[{style}]{level.size}[/]",
                f"[{COLORS['dim']}]{level.cumulative_depth}[/]",
            )
    else:
        table.add_row(
            f"[{COLORS['danger']}]QUOTES PULLED[/]", "", "",
        )

    return Panel(
        table,
        title=f"[{COLORS['header']}] ORDER BOOK [/]",
        border_style="bright_green",
        box=box.HEAVY,
    )


def build_toxicity_panel(state) -> Panel:
    """Toxicity/information metrics panel."""
    vpin_str = _color_vpin(state.vpin, state.vpin_alert)

    content = Text.from_markup(
        f"  [{COLORS['muted']}]VPIN:[/]      {vpin_str}\n\n"
        f"  [{COLORS['muted']}]Kyle's \u03bb:[/]  [{COLORS['accent']}]{state.kyle_lambda:.4f}[/]\n\n"
        f"  [{COLORS['muted']}]Informed:[/]  [{COLORS['accent']}]{state.informed_pct * 100:.0f}%[/]\n\n"
        f"  [{COLORS['muted']}]Spread:[/]    [{COLORS['accent']}]{state.spread:.4f}[/]\n\n"
        f"  [{COLORS['muted']}]Mid:[/]       [{COLORS['accent']}]${state.mid_price:.4f}[/]\n\n"
        f"  [{COLORS['muted']}]Delta:[/]     [{COLORS['accent']}]{state.inventory:+.0f}[/]"
    )

    alert_border = "bright_red" if state.vpin_alert == "DANGER" else \
                   "bright_yellow" if state.vpin_alert == "ELEVATED" else "bright_green"

    return Panel(
        content,
        title=f"[{COLORS['header']}] TOXICITY [/]",
        border_style=alert_border,
        box=box.HEAVY,
    )


def build_pnl_histogram(state) -> Panel:
    """ASCII histogram of session P&L distribution."""
    pnls = state.session_pnls

    if len(pnls) < 2:
        content = Text.from_markup(
            f"  [{COLORS['dim']}]Waiting for more sessions...[/]"
        )
    else:
        # Build histogram
        n_bins = min(30, max(10, len(pnls) // 3))
        counts, bin_edges = np.histogram(pnls, bins=n_bins)
        max_count = max(counts) if max(counts) > 0 else 1
        bar_width = 40

        lines = []
        for i, count in enumerate(counts):
            bar_len = int((count / max_count) * bar_width)
            mid_val = (bin_edges[i] + bin_edges[i + 1]) / 2
            color = COLORS['positive'] if mid_val >= 0 else COLORS['negative']
            bar = "\u2588" * bar_len
            lines.append(f"  [{color}]{bar}[/]")

        mean_pnl = np.mean(pnls)
        lines.append(f"\n  [{COLORS['muted']}]\u03bc = {_color_pnl(mean_pnl)} [{COLORS['muted']}]/ session   "
                      f"n = {len(pnls)}[/]")

        content = Text.from_markup("\n".join(lines))

    return Panel(
        content,
        title=f"[{COLORS['header']}] P&L DISTRIBUTION [/]",
        border_style="bright_green",
        box=box.HEAVY,
    )


def build_transactions_panel(state) -> Panel:
    """Recent fills/transactions table."""
    table = Table(
        box=None,
        show_header=True,
        header_style=COLORS['muted'],
        padding=(0, 1),
    )
    table.add_column("SIDE", min_width=6)
    table.add_column("PRICE", justify="right", min_width=10)
    table.add_column("SIZE", justify="right", min_width=6)
    table.add_column("INV AFTER", justify="right", min_width=10)

    for fill in reversed(state.recent_fills[-8:]):
        if fill.side == "BUY":
            side_str = f"[{COLORS['positive']}]\u25b2 BUY[/]"
        else:
            side_str = f"[{COLORS['negative']}]\u25bc SELL[/]"

        table.add_row(
            side_str,
            f"[{COLORS['neutral']}]${fill.price:.4f}[/]",
            f"[{COLORS['neutral']}]{fill.size:.0f}[/]",
            f"[{COLORS['accent']}]{fill.inventory_after:+.0f}[/]",
        )

    if not state.recent_fills:
        table.add_row(
            f"[{COLORS['dim']}]---[/]",
            f"[{COLORS['dim']}]waiting...[/]",
            "", "",
        )

    return Panel(
        table,
        title=f"[{COLORS['header']}] RECENT TRANSACTIONS [/]",
        border_style="bright_green",
        box=box.HEAVY,
    )


def build_header(state) -> Text:
    """Title bar."""
    circuit = "ACTIVE" if state.quotes_pulled else "STANDBY"
    circuit_color = COLORS['danger'] if state.quotes_pulled else COLORS['positive']

    return Text.from_markup(
        f" [{COLORS['title']}]\u2588\u2588 AS MARKET MAKER[/]"
        f"  [{COLORS['dim']}]\u2500\u2500\u2500[/]  "
        f"[{COLORS['muted']}]VPIN CIRCUIT BREAKER:[/] "
        f"[{circuit_color}]{circuit}[/]"
        f"  [{COLORS['dim']}]\u2500\u2500\u2500[/]  "
        f"[{COLORS['muted']}]tick {state.tick}/{int(state.time_remaining + state.tick)}[/]"
    )


def build_layout(state) -> Layout:
    """Assemble the full dashboard layout."""
    layout = Layout()

    layout.split_column(
        Layout(name="header", size=1),
        Layout(name="positions", size=7),
        Layout(name="middle", size=16),
        Layout(name="bottom", size=12),
    )

    # Middle: order book + toxicity side by side
    layout["middle"].split_row(
        Layout(name="orderbook", ratio=3),
        Layout(name="toxicity", ratio=2),
    )

    # Bottom: P&L histogram + recent transactions
    layout["bottom"].split_row(
        Layout(name="pnl_hist", ratio=3),
        Layout(name="transactions", ratio=2),
    )

    layout["header"].update(build_header(state))
    layout["positions"].update(build_positions_panel(state))
    layout["orderbook"].update(build_orderbook_panel(state))
    layout["toxicity"].update(build_toxicity_panel(state))
    layout["pnl_hist"].update(build_pnl_histogram(state))
    layout["transactions"].update(build_transactions_panel(state))

    return layout


class Dashboard:
    """
    Live terminal dashboard using Rich.

    Usage:
        dashboard = Dashboard()
        dashboard.start()
        # ... update state ...
        dashboard.update(state)
        # ... when done ...
        dashboard.stop()
    """

    def __init__(self):
        self.console = Console()
        self.live: Live = None

    def start(self):
        self.live = Live(
            console=self.console,
            refresh_per_second=8,
            screen=True,
        )
        self.live.start()

    def update(self, state):
        if self.live:
            self.live.update(build_layout(state))

    def stop(self):
        if self.live:
            self.live.stop()
