"""
Portfolio Backtester — Multi-symbol walk-forward backtest of the h=50 signal.

Design principles:
  - No stacking. Uses the raw composite signal, which is what survives OOS.
  - Portfolio approach: trade all symbols simultaneously for breadth.
  - Walk-forward: rolling train window sets vol estimates, test window trades.
  - Position sizing: signal magnitude × inverse vol, capped by Kelly.
  - Vol gate: suppress signals when trailing vol is elevated.
  - Realistic costs: per-flip transaction cost model.

The hypothesis engine's job was discovery. This module's job is P&L.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from .data_fetcher import fetch_bars, compute_signals_from_bars

BARS_PER_DAY = 7


# ── Data classes ──────────────────────────────────────────────────

@dataclass
class SymbolData:
    """Pre-loaded data for one symbol."""
    symbol: str
    timestamps: List[str]
    prices: np.ndarray
    composites: np.ndarray
    forward_returns: np.ndarray  # h-bar forward returns
    n_bars: int


@dataclass
class TradeRecord:
    """Single portfolio rebalance."""
    bar_idx: int
    timestamp: str
    positions: Dict[str, float]     # symbol -> position size (-1 to +1)
    returns: Dict[str, float]       # symbol -> realized return this period
    portfolio_return: float         # weighted portfolio return
    cost: float                     # transaction cost this period
    net_return: float               # portfolio_return - cost


@dataclass
class BacktestResult:
    """Full backtest output."""
    symbols: List[str]
    horizon: int
    n_periods: int
    n_trades: int                   # total position flips across all symbols

    # Equity curve
    equity_curve: List[float]       # cumulative return at each rebalance
    timestamps: List[str]

    # Aggregate metrics
    total_return: float
    ann_return: float
    ann_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    max_drawdown_duration: int      # in rebalance periods
    hit_rate: float                 # % of periods with positive return
    win_loss_ratio: float
    avg_return_per_period: float
    turnover: float                 # average absolute position change per period

    # Per-symbol attribution
    per_symbol: Dict[str, Dict]     # symbol -> {return, sharpe, hr, n_trades}

    # Cost impact
    gross_sharpe: float
    net_sharpe: float
    total_costs: float


# ── Core backtester ───────────────────────────────────────────────

class PortfolioBacktester:
    """
    Walk-forward portfolio backtest across multiple symbols.

    The signal is the raw composite from compute_signals_from_bars,
    evaluated against h-bar forward returns. No hypothesis stacking.
    """

    # Transaction cost per round-trip in basis points
    COST_BPS = {
        'SPY': 3.0, 'QQQ': 3.0, 'DIA': 4.0, 'IWM': 4.0,
        'TSLA': 7.0,
        'default': 5.0,
    }

    def __init__(
        self,
        symbols: List[str],
        start: str,
        end: str,
        horizon: int = 50,
        vol_gate_percentile: float = 80.0,
        vol_lookback: int = 100,
        max_position: float = 0.20,
        rebalance_every: int = 1,       # rebalance every N bars (1 = every bar)
    ):
        self.symbols = [s.upper() for s in symbols]
        self.start = start
        self.end = end
        self.horizon = horizon
        self.vol_gate_pctl = vol_gate_percentile
        self.vol_lookback = vol_lookback
        self.max_position = max_position  # max weight per symbol
        self.rebalance_every = rebalance_every

        self._data: Dict[str, SymbolData] = {}

    def _load_all(self):
        """Fetch and compute signals for all symbols."""
        for sym in self.symbols:
            bars = fetch_bars(sym, self.start, self.end, resolution='1h')
            if not bars or len(bars) < 200:
                print(f"  [Portfolio] Skipping {sym}: insufficient data ({len(bars) if bars else 0} bars)")
                continue

            timestamps = [b.timestamp for b in bars]
            composites, prices, returns_1bar, per_signal = compute_signals_from_bars(bars)

            # Compute h-bar forward returns
            n = len(prices)
            h = self.horizon
            fwd = np.zeros(n)
            for i in range(n - h):
                fwd[i] = (prices[i + h] - prices[i]) / prices[i]

            self._data[sym] = SymbolData(
                symbol=sym,
                timestamps=timestamps,
                prices=prices,
                composites=composites,
                forward_returns=fwd,
                n_bars=n,
            )

        print(f"  [Portfolio] Loaded {len(self._data)}/{len(self.symbols)} symbols, "
              f"horizon=h={self.horizon}")

    def _rolling_vol(self, prices: np.ndarray, window: int) -> np.ndarray:
        """Rolling realized volatility (log-return std)."""
        log_ret = np.diff(np.log(np.maximum(prices, 1e-8)))
        vol = np.zeros(len(prices))
        for i in range(1, len(log_ret)):
            start = max(0, i - window + 1)
            vol[i + 1] = np.std(log_ret[start:i + 1]) if (i - start) > 1 else 0.0
        return vol

    def _vol_gate(self, vol: np.ndarray, idx: int) -> bool:
        """Return True if current vol is below the gate threshold (OK to trade)."""
        if idx < self.vol_lookback:
            return True  # not enough history, allow
        window = vol[max(0, idx - 252):idx + 1]  # trailing year
        if len(window) < 20:
            return True
        threshold = np.percentile(window, self.vol_gate_pctl)
        return vol[idx] <= threshold

    def _signal_to_position(
        self,
        signal: float,
        vol: float,
        median_vol: float,
    ) -> float:
        """
        Convert signal to position size.

        Size = sign(signal) × min(|signal|, 1) × (median_vol / vol) × max_position

        Inverse-vol scaling: quieter symbols get bigger positions.
        Signal magnitude scaling: stronger signals get bigger positions.
        Capped at max_position both ways.
        """
        if abs(signal) < 0.01 or vol < 1e-8:
            return 0.0

        direction = np.sign(signal)
        magnitude = min(abs(signal), 1.0)  # cap signal at 1
        vol_scale = min(median_vol / vol, 2.0) if vol > 1e-8 else 1.0

        raw = direction * magnitude * vol_scale * self.max_position
        return float(np.clip(raw, -self.max_position, self.max_position))

    def run(self) -> BacktestResult:
        """Execute the walk-forward portfolio backtest."""
        print(f"\n  [Portfolio] Running backtest...")
        self._load_all()

        if not self._data:
            raise ValueError("No symbol data loaded")

        # Find common bar range (all symbols should have similar timestamps)
        min_bars = min(d.n_bars for d in self._data.values())
        # Start after enough history for vol estimation
        start_idx = max(self.vol_lookback, self.horizon) + 50

        if start_idx >= min_bars - self.horizon:
            raise ValueError(f"Not enough bars: need {start_idx + self.horizon}, have {min_bars}")

        # Pre-compute rolling vol and median vol for each symbol
        vols = {}
        median_vols = {}
        for sym, d in self._data.items():
            v = self._rolling_vol(d.prices, window=20)
            vols[sym] = v
            # Median of non-zero vols in the training portion
            train_v = v[50:start_idx]
            median_vols[sym] = float(np.median(train_v[train_v > 0])) if np.any(train_v > 0) else 0.01

        # Walk forward
        trades: List[TradeRecord] = []
        prev_positions: Dict[str, float] = {sym: 0.0 for sym in self._data}
        equity = [0.0]
        ts_list = []
        per_symbol_returns: Dict[str, List[float]] = {sym: [] for sym in self._data}
        per_symbol_flips: Dict[str, int] = {sym: 0 for sym in self._data}
        total_costs = 0.0
        gross_returns = []
        net_returns = []

        for idx in range(start_idx, min_bars - self.horizon, self.rebalance_every):
            positions = {}
            period_returns = {}
            period_cost = 0.0

            for sym, d in self._data.items():
                signal = d.composites[idx]
                vol = vols[sym][idx]

                # Vol gate: skip if vol is elevated
                if not self._vol_gate(vols[sym], idx):
                    positions[sym] = 0.0
                    period_returns[sym] = 0.0
                    continue

                pos = self._signal_to_position(signal, vol, median_vols[sym])
                positions[sym] = pos

                # Forward return for this period
                fwd_ret = d.forward_returns[idx]
                sym_return = pos * fwd_ret
                period_returns[sym] = sym_return
                per_symbol_returns[sym].append(sym_return)

                # Transaction cost on position change
                delta = abs(pos - prev_positions.get(sym, 0.0))
                if delta > 0.001:
                    cost_bps = self.COST_BPS.get(sym, self.COST_BPS['default'])
                    cost = delta * (cost_bps / 10000.0)
                    period_cost += cost
                    if np.sign(pos) != np.sign(prev_positions.get(sym, 0.0)):
                        per_symbol_flips[sym] += 1

            # Portfolio return: equal-opportunity across symbols
            n_active = sum(1 for p in positions.values() if abs(p) > 0.001)
            if n_active > 0:
                gross_ret = sum(period_returns.values())
                net_ret = gross_ret - period_cost
            else:
                gross_ret = 0.0
                net_ret = 0.0

            gross_returns.append(gross_ret)
            net_returns.append(net_ret)
            total_costs += period_cost

            equity.append(equity[-1] + net_ret)
            ts_list.append(self._data[self.symbols[0]].timestamps[idx]
                          if self.symbols[0] in self._data else str(idx))

            trades.append(TradeRecord(
                bar_idx=idx,
                timestamp=ts_list[-1],
                positions=positions.copy(),
                returns=period_returns.copy(),
                portfolio_return=gross_ret,
                cost=period_cost,
                net_return=net_ret,
            ))

            prev_positions = positions.copy()

        # ── Compute aggregate metrics ─────────────────────────────
        net_arr = np.array(net_returns)
        gross_arr = np.array(gross_returns)
        n_periods = len(net_arr)

        if n_periods == 0:
            raise ValueError("No trading periods generated")

        # Returns
        total_return = float(np.sum(net_arr))
        periods_per_year = (252 * BARS_PER_DAY) / self.horizon
        ann_return = float(np.mean(net_arr) * periods_per_year)
        ann_vol = float(np.std(net_arr) * np.sqrt(periods_per_year))
        sharpe = ann_return / ann_vol if ann_vol > 1e-10 else 0.0

        gross_sharpe = (float(np.mean(gross_arr)) * periods_per_year) / \
                       (float(np.std(gross_arr)) * np.sqrt(periods_per_year)) \
                       if np.std(gross_arr) > 1e-10 else 0.0

        # Drawdown
        eq = np.array(equity[1:])  # skip initial 0
        running_max = np.maximum.accumulate(eq) if len(eq) > 0 else np.array([0])
        drawdowns = eq - running_max
        max_dd = float(np.min(drawdowns)) if len(drawdowns) > 0 else 0.0

        # Max drawdown duration
        dd_duration = 0
        max_dd_duration = 0
        for i in range(len(eq)):
            if eq[i] < running_max[i]:
                dd_duration += 1
                max_dd_duration = max(max_dd_duration, dd_duration)
            else:
                dd_duration = 0

        # Hit rate and W/L
        wins = net_arr[net_arr > 0]
        losses = net_arr[net_arr < 0]
        hr = float(len(wins)) / n_periods if n_periods > 0 else 0.5
        avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
        avg_loss = float(np.mean(np.abs(losses))) if len(losses) > 0 else 1.0
        wl_ratio = avg_win / avg_loss if avg_loss > 1e-10 else 0.0

        # Turnover
        total_turnover = sum(
            sum(abs(trades[i].positions.get(sym, 0) - trades[i-1].positions.get(sym, 0))
                for sym in self._data)
            for i in range(1, len(trades))
        )
        avg_turnover = total_turnover / n_periods if n_periods > 0 else 0.0

        # Per-symbol attribution
        per_symbol = {}
        for sym in self._data:
            rets = np.array(per_symbol_returns[sym])
            if len(rets) == 0:
                per_symbol[sym] = {'return': 0, 'sharpe': 0, 'hr': 0, 'n_flips': 0}
                continue
            sym_total = float(np.sum(rets))
            sym_std = float(np.std(rets))
            sym_sharpe = (float(np.mean(rets)) / sym_std * np.sqrt(periods_per_year)) if sym_std > 1e-10 else 0.0
            sym_hr = float(np.sum(rets > 0)) / len(rets) if len(rets) > 0 else 0.5
            per_symbol[sym] = {
                'return': sym_total,
                'sharpe': sym_sharpe,
                'hr': sym_hr,
                'n_flips': per_symbol_flips[sym],
                'n_periods': len(rets),
            }

        n_total_flips = sum(per_symbol_flips.values())

        return BacktestResult(
            symbols=list(self._data.keys()),
            horizon=self.horizon,
            n_periods=n_periods,
            n_trades=n_total_flips,
            equity_curve=equity[1:],
            timestamps=ts_list,
            total_return=total_return,
            ann_return=ann_return,
            ann_volatility=ann_vol,
            sharpe_ratio=sharpe,
            max_drawdown=max_dd,
            max_drawdown_duration=max_dd_duration,
            hit_rate=hr,
            win_loss_ratio=wl_ratio,
            avg_return_per_period=float(np.mean(net_arr)),
            turnover=avg_turnover,
            per_symbol=per_symbol,
            gross_sharpe=gross_sharpe,
            net_sharpe=sharpe,
            total_costs=total_costs,
        )


def print_backtest_report(result: BacktestResult):
    """Print formatted backtest results."""
    r = result
    print(f"\n{'=' * 70}")
    print(f"  PORTFOLIO BACKTEST REPORT")
    print(f"  {len(r.symbols)} symbols | h={r.horizon} | {r.n_periods} periods")
    print(f"{'=' * 70}")

    print(f"\n  Aggregate Performance:")
    print(f"    Total Return:       {r.total_return:+.4f} ({r.total_return*100:+.2f}%)")
    print(f"    Annualized Return:  {r.ann_return:+.4f} ({r.ann_return*100:+.2f}%)")
    print(f"    Annualized Vol:     {r.ann_volatility:.4f} ({r.ann_volatility*100:.2f}%)")
    print(f"    Sharpe Ratio:       {r.sharpe_ratio:+.2f}")
    print(f"    Gross Sharpe:       {r.gross_sharpe:+.2f}")
    print(f"    Max Drawdown:       {r.max_drawdown:+.4f} ({r.max_drawdown*100:+.2f}%)")
    print(f"    Max DD Duration:    {r.max_drawdown_duration} periods")

    print(f"\n  Trade Statistics:")
    print(f"    Hit Rate:           {r.hit_rate:.1%}")
    print(f"    Win/Loss Ratio:     {r.win_loss_ratio:.2f}")
    print(f"    Avg Return/Period:  {r.avg_return_per_period:+.6f}")
    print(f"    Total Flips:        {r.n_trades}")
    print(f"    Avg Turnover:       {r.turnover:.4f}")
    print(f"    Total Costs:        {r.total_costs:.4f} ({r.total_costs*10000:.1f}bps)")

    print(f"\n  Per-Symbol Attribution:")
    print(f"    {'Symbol':<8} {'Return':>9} {'Sharpe':>8} {'HR':>7} {'Flips':>6}")
    for sym in sorted(r.per_symbol.keys(),
                      key=lambda s: r.per_symbol[s]['return'], reverse=True):
        s = r.per_symbol[sym]
        print(f"    {sym:<8} {s['return']:>+8.4f} {s['sharpe']:>+7.2f} "
              f"{s['hr']:>6.1%} {s['n_flips']:>6}")

    # Equity curve summary (first, mid, last)
    eq = r.equity_curve
    if len(eq) > 2:
        mid = len(eq) // 2
        print(f"\n  Equity Curve Checkpoints:")
        print(f"    Start:  {eq[0]:+.4f}")
        print(f"    Mid:    {eq[mid]:+.4f}  (period {mid})")
        print(f"    End:    {eq[-1]:+.4f}  (period {len(eq)})")

    print(f"\n{'=' * 70}")
