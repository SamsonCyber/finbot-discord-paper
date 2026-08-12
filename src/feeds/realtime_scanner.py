"""
Real-Time Scanner - continuous intraday engine for the agent.

Polls the TradingView screener (real-time when a session cookie is present, see
tv_session) on a short interval during market hours and fires EVENT-DRIVEN
alerts: it tracks each ticker's per-scan state and fires only on a NEW state
transition (the breakout candle, the volume-spike crossing) - not while a
condition merely persists.

It also ingests asynchronous flow / insider events (the UnusualWhales Premium
Discord bridge, the Tradier OptionsScanner, SEC/Finnhub insider) and fuses
everything into a per-ticker CONFLUENCE conviction score that routes by tier:

    HIGH  conviction (multi-signal, passes tech-bias) -> #alerts  (ping)
    MED   (single strong signal / curated watchlist)  -> #watch
    LOW   (single weak signal, raw flow)              -> #research

Framework-agnostic: emits standardized alert dicts via the on_alert callback.
The Discord bot wires on_alert -> deliver_realtime_alert. This module never
imports discord and degrades gracefully with zero optional keys.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from datetime import time as dtime
from zoneinfo import ZoneInfo

from src.discord.config import REALTIME_SCANNER_CONFIG as CFG
from src.feeds import tv_session

log = logging.getLogger("raven.realtime_scanner")

# ── Signal type constants ────────────────────────────────────────────
RVOL_SPIKE = "RVOL_SPIKE"
BREAKOUT = "BREAKOUT"
GAP_AND_GO = "GAP_AND_GO"
MOMENTUM_ACCEL = "MOMENTUM_ACCEL"
OPTIONS_FLOW = "OPTIONS_FLOW"     # Tradier/yfinance OptionsScanner
UW_FLOW = "UW_FLOW"               # UnusualWhales Premium Discord bridge
INSIDER_BUY = "INSIDER_BUY"
CONGRESS = "CONGRESS"
DARK_POOL = "DARK_POOL"

# ── Fine-tuned composite setups (finbot-signal-indicators spec) ──
OVERSOLD_RECLAIM = "OVERSOLD_RECLAIM"        # #1 bounce: pullback-in-uptrend reclaim
FIRST_LEG_RECOVERY = "FIRST_LEG_RECOVERY"    # #2 bounce: early lift off a deep base (workhorse)
QULLA_PULLBACK = "QULLA_PULLBACK"            # #3 Qulla: MA-stack leader pullback
EPISODIC_PIVOT = "EPISODIC_PIVOT"            # #4 Qulla: catalyst gap off a base
VCP_BREAKOUT = "VCP_BREAKOUT"                # #5 breakout: upper-BB coil break
HIGH_52W_BREAKOUT = "HIGH_52W_BREAKOUT"      # #6 breakout: 52w-high, trend-confirmed
FLOW_ACCUMULATION = "FLOW_ACCUMULATION"      # #8 UW: repeat-hitter / sweep cluster
SQUEEZE_SETUP = "SQUEEZE_SETUP"              # #9 low-float ignition (DTC/GEX = P4 enrich)
STEALTH_ACCUMULATION = "STEALTH_ACCUMULATION"  # #10 high-vol/flat-price near base

# #7 FLOW_CONFIRMED_BREAK is an escalator (flow amplifier in _conviction), not a solo type.

# Breakout-family setups subject to the chase/extension demotion guard.
BREAKOUT_FAMILY = {BREAKOUT, VCP_BREAKOUT, HIGH_52W_BREAKOUT}
# Options-flow signal types (escalate via confluence; never solo-ping #alerts).
FLOW_TYPES = {UW_FLOW, OPTIONS_FLOW, FLOW_ACCUMULATION}
# Insider/structural overlays (fuse mid-priority).
OVERLAY_TYPES = {INSIDER_BUY, CONGRESS, DARK_POOL}

# Fields pulled per scan (subset of scanner.SCAN_FIELDS the detectors use)
SCAN_FIELDS = [
    "name", "close", "change", "gap", "open", "high", "low",
    "volume", "relative_volume_10d_calc", "average_volume_10d_calc",
    "market_cap_basic", "float_shares_outstanding", "sector", "exchange", "type", "country",
    "RSI", "MACD.macd", "MACD.signal", "ADX", "ATR",
    "EMA10", "EMA20", "EMA50",
    "SMA20", "SMA50", "SMA100", "SMA200",
    "BB.upper", "BB.lower",
    "price_52_week_high", "price_52_week_low", "Low.All",
    "Perf.1M", "Perf.3M", "Perf.6M",
]

AlertCallback = Callable[[dict], "Awaitable[None] | None"]


def _f(v, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


@dataclass
class _SignalHit:
    weight: float
    ts: float
    detail: str = ""
    sentiment: str = "BULLISH"


@dataclass
class TickerState:
    # last-scan detector booleans (transition detection)
    in_rvol: bool = False
    in_breakout: bool = False
    in_momo: bool = False
    gapped_today: bool = False
    last_close: float = 0.0
    # new-setup transition flags (fire on entering the state, not while it persists)
    in_oversold: bool = False
    in_first_leg: bool = False
    in_qulla: bool = False
    in_vcp: bool = False
    in_high52: bool = False
    in_stealth: bool = False
    in_squeeze: bool = False
    ep_today: bool = False             # episodic pivot: once/day like gap
    # UW flow cluster accumulator (for FLOW_ACCUMULATION): [(ts, premium, fingerprint)]
    uw_prints: list = field(default_factory=list)
    # confluence: signal_type -> latest hit (within window)
    signals: dict[str, _SignalHit] = field(default_factory=dict)
    # last screener context for this ticker (so async ingests have price/sector)
    ctx: dict = field(default_factory=dict)
    # emission dedup
    last_emit_ts: float = 0.0
    last_emit_tier: str = ""          # "", "low", "medium", "high"
    last_emit_types: set = field(default_factory=set)  # signal set at last emit (dedup)
    day: str = ""                      # YYYY-MM-DD, resets daily booleans

_TIER_RANK = {"": -1, "low": 0, "medium": 1, "high": 2}


class RealtimeScanner:
    """Continuous intraday scanner. Start once; runs until stop()."""

    def __init__(self, on_alert: AlertCallback | None = None,
                 config: dict | None = None):
        self.cfg = {**CFG, **(config or {})}
        self.on_alert = on_alert
        self._running = False
        self._task: asyncio.Task | None = None
        self._states: dict[str, TickerState] = {}
        self._dirty: set[str] = set()   # tickers with new signals awaiting a coalesced flush
        self._tz = ZoneInfo(self.cfg.get("market_tz", "America/New_York"))
        self._watch_tiers: dict[str, set[str]] = {}
        self._scans = 0
        self._alerts_emitted = 0
        self._last_scan_ts = 0.0
        self._last_universe = 0

    # ── lifecycle ────────────────────────────────────────────────────

    def set_alert_callback(self, cb: AlertCallback) -> None:
        self.on_alert = cb

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._reload_watchlists()
        log.info("RealtimeScanner starting (interval=%ss, realtime=%s)",
                 self.cfg["poll_interval"], tv_session.realtime_available())
        self._task = asyncio.current_task()
        await self._loop()

    def stop(self) -> None:
        self._running = False

    def stats(self) -> dict:
        return {
            "running": self._running,
            "realtime": tv_session.realtime_available(),
            "scans": self._scans,
            "alerts_emitted": self._alerts_emitted,
            "tracked_tickers": len(self._states),
            "last_universe": self._last_universe,
            "last_scan_ago_s": round(time.time() - self._last_scan_ts, 1) if self._last_scan_ts else None,
            "market_open": self.is_market_open(),
        }

    # ── market hours ─────────────────────────────────────────────────

    def _now(self) -> datetime:
        return datetime.now(self._tz)

    @staticmethod
    def _hhmm(s: str) -> dtime:
        h, m = s.split(":")
        return dtime(int(h), int(m))

    def is_market_open(self, now: datetime | None = None) -> bool:
        now = now or self._now()
        if now.weekday() >= 5:  # Sat/Sun
            return False
        s = self.cfg["session"]
        t = now.time()
        open_t = self._hhmm(s["premarket_open"]) if self.cfg.get("scan_premarket") else self._hhmm(s["open"])
        close_t = self._hhmm(s["afterhours_close"]) if self.cfg.get("scan_afterhours") else self._hhmm(s["close"])
        return open_t <= t <= close_t

    # ── main loop ────────────────────────────────────────────────────

    async def _loop(self) -> None:
        await asyncio.sleep(2)
        while self._running:
            try:
                if self.is_market_open():
                    await self._scan_once()
                    sleep_s = self.cfg["poll_interval"]
                else:
                    sleep_s = 60  # idle poll when closed
            except Exception as ex:
                log.warning("scan cycle error: %s", ex)
                sleep_s = self.cfg["poll_interval"]
            await asyncio.sleep(sleep_s)

    def _reload_watchlists(self) -> None:
        try:
            from src.scanner_runner import _load_watchlist_tiers
            self._watch_tiers = _load_watchlist_tiers()
        except Exception:
            self._watch_tiers = {"tier1_core": set(), "tier2_watch": set()}

    def _build_query(self):
        from tradingview_screener import Query, col
        rvol_floor = 1.5  # pull anything mildly active; detectors gate harder
        q = (
            Query()
            .select(*SCAN_FIELDS)
            .where(
                col("type") == "stock",
                col("exchange").isin(["NASDAQ", "NYSE", "AMEX"]),
                col("close") >= 3,
                col("relative_volume_10d_calc") >= rvol_floor,
            )
            .order_by("relative_volume_10d_calc", ascending=False)
            .limit(int(self.cfg.get("universe_limit", 300)))
        )
        return q

    async def _scan_once(self) -> None:
        # Reset per-day booleans at the first scan of a new day.
        today = self._now().strftime("%Y-%m-%d")

        loop = asyncio.get_event_loop()
        try:
            q = self._build_query()
            count, df = await loop.run_in_executor(None, tv_session.screen, q)
        except Exception as ex:
            log.warning("screen failed: %s", ex)
            return

        self._scans += 1
        self._last_scan_ts = time.time()
        if df is None or len(df) == 0:
            self._last_universe = 0
            return
        self._last_universe = len(df)

        regime = self._vix_regime()
        records = df.to_dict("records")
        # universe-relative 3M relative-strength percentile (Qullamaggie leader gate)
        perf_rank = self._perf3m_percentiles(records)
        for row in records:
            symbol = self._symbol(row)
            if not symbol:
                continue
            st = self._states.setdefault(symbol, TickerState())
            if st.day != today:
                st.day = today
                st.gapped_today = False
                st.ep_today = False
            st.ctx = self._ctx_from_row(symbol, row)
            st.ctx["perf3m_pct"] = perf_rank.get(symbol, 50.0)

            # Record every detected signal WITHOUT emitting; one flush per ticker below.
            for sig_type, detail, sentiment in self._detect(symbol, row, st, regime):
                self._record(symbol, sig_type, detail, sentiment)
        # Coalesced emit: at most ONE consolidated alert per ticker per scan tick.
        await self._flush()

    # ── detectors (return [(signal_type, detail, sentiment), ...]) ────

    def _detect(self, symbol: str, row: dict, st: TickerState, regime: dict):
        out = []
        close = _f(row.get("close"))
        change = _f(row.get("change"))
        rvol = _f(row.get("relative_volume_10d_calc"))
        avg_vol = _f(row.get("average_volume_10d_calc"))
        dollar_vol = close * avg_vol * max(rvol, 1.0)
        gap = _f(row.get("gap"))
        rsi = _f(row.get("RSI"))
        opn = _f(row.get("open"))
        ema10 = _f(row.get("EMA10"))
        ema20 = _f(row.get("EMA20"))
        ema50 = _f(row.get("EMA50"))
        sma20 = _f(row.get("SMA20"))
        sma50 = _f(row.get("SMA50"))
        sma100 = _f(row.get("SMA100"))
        sma200 = _f(row.get("SMA200"))
        macd = _f(row.get("MACD.macd"))
        macd_sig = _f(row.get("MACD.signal"))
        adx = _f(row.get("ADX"))
        atr = _f(row.get("ATR"))
        bb_upper = _f(row.get("BB.upper"))
        bb_lower = _f(row.get("BB.lower"))
        hi52 = _f(row.get("price_52_week_high"))
        lo52 = _f(row.get("price_52_week_low")) or _f(row.get("Low.All"))
        perf1m = _f(row.get("Perf.1M"))
        perf3m = _f(row.get("Perf.3M"))
        perf6m = _f(row.get("Perf.6M"))
        flt = _f(row.get("float_shares_outstanding"))
        mktcap = _f(row.get("market_cap_basic"))
        perf3m_pct = _f(st.ctx.get("perf3m_pct"), 50.0)

        # ── derived ──
        adr_pct = (atr / close * 100.0) if (atr and close) else 0.0
        ext_ema10 = ((close - ema10) / ema10 * 100.0) if ema10 else 0.0
        off_low = ((close - lo52) / lo52 * 100.0) if lo52 else 0.0
        dist52 = ((hi52 - close) / close * 100.0) if (hi52 and close) else 0.0

        liquid = dollar_vol >= self.cfg["min_dollar_volume"]

        # ── chase / extension flag (breakout-family setups demote when extended) ──
        chase_chg = self.cfg.get("chase_change", 10.0)
        chase_rsi = self.cfg.get("chase_rsi", 68)
        extended = (
            change >= chase_chg
            or (rsi >= chase_rsi and bb_upper > 0 and close > bb_upper)
            or perf3m > 100.0
            or (adr_pct > 0 and ext_ema10 > adr_pct * self.cfg.get("extension_adr_mult", 1.0))
        )
        st.ctx["extended"] = extended

        # ── RVOL spike (VIX-regime-aware floor) ──
        rvol_trigger = max(self.cfg["rvol_spike"], regime.get("rel_vol_min", 0))
        now_rvol = liquid and rvol >= rvol_trigger and change > 0
        if now_rvol and not st.in_rvol:
            out.append((RVOL_SPIKE, f"RVOL {rvol:.1f}x, +{change:.1f}%", "BULLISH"))
        st.in_rvol = now_rvol

        # ── Breakout: at/above 52w high OR above upper Bollinger, with volume ──
        eps = self.cfg["breakout_eps"]
        at_52w = hi52 > 0 and close >= hi52 * (1 - eps)
        above_bb = bb_upper > 0 and close > bb_upper
        now_brk = liquid and rvol >= 1.5 and change > 0 and (at_52w or above_bb)
        if now_brk and not st.in_breakout:
            tag = "52w high" if at_52w else "BB breakout"
            out.append((BREAKOUT, f"{tag} @ {close:.2f}, RVOL {rvol:.1f}x", "BULLISH"))
        st.in_breakout = now_brk

        # ── Gap-and-go: gap up >= threshold and holding (once/day) ──
        if not st.gapped_today and liquid and gap >= self.cfg["gap_pct"] and change > 0:
            st.gapped_today = True
            out.append((GAP_AND_GO, f"gap +{gap:.1f}%, holding +{change:.1f}%", "BULLISH"))

        # ── Momentum acceleration: RSI band + EMA stack + meaningful move ──
        lo, hi = self.cfg["momentum_rsi"]
        change_floor = regime.get("change_big", 5) * 0.5
        now_momo = (
            liquid and lo <= rsi <= hi and change >= change_floor
            and ema10 > 0 and ema20 > 0 and close > ema10 >= ema20
        )
        if now_momo and not st.in_momo:
            out.append((MOMENTUM_ACCEL, f"RSI {rsi:.0f}, +{change:.1f}% over EMA10/20", "BULLISH"))
        st.in_momo = now_momo

        # ── #1 OVERSOLD_RECLAIM: shallow pullback in an uptrend, reclaiming EMA10 ──
        # (RSI-14 oversold band is the snapshot proxy; intraday RSI(2) is a P-future refinement)
        os_lo, os_hi = self.cfg.get("oversold_reclaim_rsi", [35, 52])
        uptrend = sma200 > 0 and close > sma200 and (sma50 == 0 or sma50 > sma200)
        reclaim = close > opn and ema10 > 0 and close >= ema10
        now_os = (
            liquid and uptrend and reclaim and os_lo <= rsi <= os_hi
            and rvol >= self.cfg.get("oversold_reclaim_rvol", 1.5) and change > 0
            and not extended
        )
        if now_os and not st.in_oversold:
            out.append((OVERSOLD_RECLAIM, f"RSI {rsi:.0f} reclaim EMA10, RVOL {rvol:.1f}x", "BULLISH"))
        st.in_oversold = now_os

        # ── #2 FIRST_LEG_RECOVERY: early lift off a deep base + MACD turning up (workhorse) ──
        fl_lo, fl_hi = self.cfg.get("first_leg_off_low", [3.0, 15.0])
        deep = (perf6m <= -self.cfg.get("first_leg_drawdown_min", 25.0)
                or dist52 >= self.cfg.get("first_leg_dist52w_min", 40.0))
        macd_turn = macd > macd_sig and macd_sig != 0
        now_fl = (
            liquid and lo52 > 0 and fl_lo <= off_low <= fl_hi and deep
            and macd_turn and rvol >= 1.5 and change > 0
        )
        if now_fl and not st.in_first_leg:
            out.append((FIRST_LEG_RECOVERY, f"+{off_low:.0f}% off low, MACD turning up", "BULLISH"))
        st.in_first_leg = now_fl

        # ── #3 QULLA_PULLBACK: MA-stack RS-leader, cooled, surfing EMA10 ──
        ma_stack = (close > ema10 > sma20 > sma50 > sma100 > sma200) and sma200 > 0
        q_lo, q_hi = self.cfg.get("qulla_rsi", [40, 60])
        leader = perf3m_pct >= self.cfg.get("qulla_rs_pct", 90) or perf3m >= 30.0
        near_ema = adr_pct > 0 and 0 <= ext_ema10 <= adr_pct * self.cfg.get("qulla_ext_adr_max", 1.0)
        now_q = (
            liquid and ma_stack and leader and q_lo <= rsi <= q_hi and near_ema
            and close > opn and rvol >= 1.5 and mktcap >= 1_000_000_000 and not extended
        )
        if now_q and not st.in_qulla:
            out.append((QULLA_PULLBACK, f"RS leader, RSI {rsi:.0f}, surfing EMA10", "BULLISH"))
        st.in_qulla = now_q

        # ── #4 EPISODIC_PIVOT: catalyst gap off a quiet base (once/day) ──
        base = abs(perf1m) <= self.cfg.get("episodic_base_perf1m", 20.0)
        if (not st.ep_today and liquid and gap >= self.cfg.get("episodic_gap", 8.0)
                and rvol >= self.cfg.get("episodic_rvol", 3.0) and change > 0
                and close > opn and base):
            st.ep_today = True
            out.append((EPISODIC_PIVOT, f"gap +{gap:.0f}% off base, RVOL {rvol:.1f}x", "BULLISH"))

        # ── #5 VCP_BREAKOUT: upper-Bollinger coil break with volume expansion ──
        now_vcp = (
            liquid and bb_upper > 0 and close > bb_upper
            and rvol >= self.cfg.get("vcp_rvol", 2.0) and change > 0 and macd > macd_sig
        )
        if now_vcp and not st.in_vcp:
            out.append((VCP_BREAKOUT, f"BB breakout @ {close:.2f}, RVOL {rvol:.1f}x", "BULLISH"))
        st.in_vcp = now_vcp

        # ── #6 HIGH_52W_BREAKOUT: 52w high, trend-confirmed (ADX + MACD + above EMA50) ──
        adx_floor = self.cfg.get("breakout52_adx", 20)
        at_52w = hi52 > 0 and close >= hi52 * (1 - self.cfg["breakout_eps"])
        now_h52 = (
            liquid and at_52w and rvol >= self.cfg.get("breakout52_rvol", 2.0)
            and adx >= adx_floor and macd > macd_sig and ema50 > 0 and close > ema50 and change > 0
        )
        if now_h52 and not st.in_high52:
            out.append((HIGH_52W_BREAKOUT, f"52w high @ {close:.2f}, ADX {adx:.0f}", "BULLISH"))
        st.in_high52 = now_h52

        # ── #9 SQUEEZE_SETUP: low-float ignition (true DTC/GEX gating = P4 enrichment) ──
        low_float = 0 < flt <= self.cfg.get("squeeze_float_max", 50_000_000)
        ignition = ema20 > 0 and close > ema20 and rvol >= self.cfg.get("squeeze_rvol", 3.0) and change > 0
        now_sq = liquid and low_float and ignition
        if now_sq and not st.in_squeeze:
            out.append((SQUEEZE_SETUP, f"low float {flt/1e6:.0f}M, reclaim EMA20 RVOL {rvol:.1f}x", "BULLISH"))
        st.in_squeeze = now_sq

        # ── #10 STEALTH_ACCUMULATION: heavy volume, flat price, hugging a base ──
        quiet = abs(change) <= self.cfg.get("stealth_change_max", 2.0)
        near_base = (sma50 > 0 and abs(close - sma50) / sma50 <= 0.03) or \
                    (ema20 > 0 and abs(close - ema20) / ema20 <= 0.03)
        now_stealth = liquid and quiet and rvol >= self.cfg.get("stealth_rvol", 2.0) and near_base
        if now_stealth and not st.in_stealth:
            out.append((STEALTH_ACCUMULATION, f"RVOL {rvol:.1f}x, price flat near base", "BULLISH"))
        st.in_stealth = now_stealth

        return out

    @staticmethod
    def _perf3m_percentiles(records: list[dict]) -> dict[str, float]:
        """Rank Perf.3M across the active universe -> {symbol: percentile 0-100}."""
        vals = []
        for r in records:
            name = (r.get("name") or "").strip().upper()
            if name:
                vals.append((name, _f(r.get("Perf.3M"))))
        if not vals:
            return {}
        ordered = sorted(vals, key=lambda kv: kv[1])
        n = len(ordered)
        return {name: round((i + 1) / n * 100.0, 1) for i, (name, _v) in enumerate(ordered)}

    # ── async external ingests (flow / insider) ──────────────────────

    async def ingest_flow(self, event: dict) -> None:
        """Ingest a normalized options-flow event (UW bridge or OptionsScanner)."""
        symbol = (event.get("symbol") or event.get("ticker") or "").upper().strip()
        if not symbol:
            return
        is_uw = event.get("source") == "unusualwhales" or event.get("source_type") == "uw"
        sig_type = UW_FLOW if is_uw else OPTIONS_FLOW
        sentiment = (event.get("sentiment") or "BULLISH").upper()
        premium = _f(event.get("premium_total") or event.get("premium"))
        if is_uw and premium and premium < self.cfg.get("uw_min_premium", 0):
            return
        opt = (event.get("option_type") or "").lower()
        detail = event.get("detail") or (
            f"{opt or 'flow'} ${premium:,.0f}" if premium else (opt or "unusual flow")
        )
        st = self._states.setdefault(symbol, TickerState())
        if event.get("price"):
            st.ctx.setdefault("price", _f(event.get("price")))

        # ── #8 FLOW_ACCUMULATION: repeat-hitter / sweep cluster (same direction, one session) ──
        if is_uw and premium:
            now = time.time()
            window = self.cfg.get("flow_cluster_window", 4 * 3600)
            fp = f"{event.get('strike','')}:{event.get('expiry','')}:{int(premium)//10000}"
            st.uw_prints = [(t, p, f) for (t, p, f) in st.uw_prints if now - t <= window]
            if fp not in {f for (_t, _p, f) in st.uw_prints}:   # dedup split legs
                st.uw_prints.append((now, premium, fp))
            distinct = len(st.uw_prints)
            agg = sum(p for (_t, p, _f) in st.uw_prints)
            if (distinct >= self.cfg.get("flow_cluster_count", 3)
                    or agg >= self.cfg.get("flow_cluster_premium", 1_000_000)):
                self._record(symbol, FLOW_ACCUMULATION,
                             f"{distinct} sweeps / ${agg:,.0f} aggregate", sentiment)

        await self._register(symbol, sig_type, detail, sentiment)

    async def ingest_insider(self, event: dict) -> None:
        """Ingest an insider-buy / congress / dark-pool event."""
        symbol = (event.get("symbol") or event.get("ticker") or "").upper().strip()
        if not symbol:
            return
        kind = (event.get("kind") or INSIDER_BUY).upper()
        if kind not in (INSIDER_BUY, CONGRESS, DARK_POOL):
            kind = INSIDER_BUY
        detail = event.get("detail") or kind.replace("_", " ").title()
        sentiment = (event.get("sentiment") or "BULLISH").upper()
        self._states.setdefault(symbol, TickerState())
        await self._register(symbol, kind, detail, sentiment)

    # ── confluence + routing ─────────────────────────────────────────

    def _record(self, symbol: str, sig_type: str, detail: str, sentiment: str) -> None:
        """Record a signal into ticker state WITHOUT emitting (scan-side coalescing).

        The scan loop records every detected signal for a ticker, then calls
        _flush() once -> a stock tripping 5 setups in one tick = ONE message.
        """
        st = self._states.setdefault(symbol, TickerState())
        now = time.time()
        weight = self.cfg["signal_weights"].get(sig_type, 0.5)
        st.signals[sig_type] = _SignalHit(weight=weight, ts=now, detail=detail, sentiment=sentiment)
        self._prune(st, now)
        self._dirty.add(symbol)

    async def _flush(self) -> None:
        """Emit at most ONE consolidated alert per dirty ticker (per scan tick)."""
        dirty = list(self._dirty)
        self._dirty.clear()
        for symbol in dirty:
            await self._evaluate_and_emit(symbol)

    async def _register(self, symbol: str, sig_type: str, detail: str, sentiment: str) -> None:
        """Record + evaluate inline. Async ingests (UW flow, insider) use this so events
        hit chat with NO delay; the dedup in _should_emit prevents duplicate spam."""
        self._record(symbol, sig_type, detail, sentiment)
        self._dirty.discard(symbol)
        await self._evaluate_and_emit(symbol)

    async def _evaluate_and_emit(self, symbol: str) -> None:
        st = self._states.setdefault(symbol, TickerState())
        now = time.time()
        conviction, contributing, tags = self._conviction(st, now)
        bias_ok = self._passes_bias(st.ctx) if st.ctx else True
        if not bias_ok and self.cfg.get("apply_tech_bias", True):
            conviction *= self.cfg.get("bias_miss_factor", 0.4)

        route = self._route(conviction)
        # Chase / extension guard: a breakout-family ping on the chase candle -> #research.
        primary = contributing[0]["type"] if contributing else ""
        if primary in BREAKOUT_FAMILY and st.ctx.get("extended") and route == "high":
            route = "low"
            tags["demoted_chase"] = True

        cur_types = set(st.signals.keys())
        if not self._should_emit(st, route, now, cur_types):
            return

        st.last_emit_ts = now
        st.last_emit_tier = route
        st.last_emit_types = cur_types
        self._alerts_emitted += 1
        await self._emit(symbol, route, round(conviction, 3), contributing, st, bias_ok, tags)

    def _prune(self, st: TickerState, now: float) -> None:
        window = self.cfg["confluence_window"]
        for k in list(st.signals.keys()):
            if now - st.signals[k].ts > window:
                del st.signals[k]

    def _conviction(self, st: TickerState, now: float):
        """Sum signal weights, then apply the PREMIUM-pair bonus and flow amplifier.

        Returns (conviction, contributing, tags).
        """
        self._prune(st, now)
        total = 0.0
        contributing = []
        for sig_type, hit in sorted(st.signals.items(), key=lambda kv: -kv[1].weight):
            total += hit.weight
            contributing.append({
                "type": sig_type, "detail": hit.detail,
                "sentiment": hit.sentiment, "weight": hit.weight,
            })
        types = set(st.signals.keys())
        tags = {"premium": False, "flow_confirmed": False}

        # PREMIUM pair: FIRST_LEG_RECOVERY + QULLA_PULLBACK (KB 100%/184, Wilson [98,100]).
        if FIRST_LEG_RECOVERY in types and QULLA_PULLBACK in types:
            total *= self.cfg.get("premium_pair_mult", 1.4)
            tags["premium"] = True

        # Flow amplifier (#7): a same-direction UW/options print confirming a technical setup.
        flow = types & FLOW_TYPES
        tech = types - FLOW_TYPES - OVERLAY_TYPES
        if flow and tech:
            if self._group_sentiment(st, flow) == self._group_sentiment(st, tech):
                total *= self.cfg.get("flow_amplifier_mult", 1.5)
                tags["flow_confirmed"] = True
            else:
                total = min(total, self.cfg.get("conviction_medium", 0.75))
                tags["flow_conflict"] = True
        return round(total, 3), contributing, tags

    @staticmethod
    def _group_sentiment(st: TickerState, types: set) -> str:
        s = {st.signals[t].sentiment for t in types if t in st.signals}
        return "BEARISH" if s == {"BEARISH"} else "BULLISH"

    def _route(self, conviction: float) -> str:
        if conviction >= self.cfg["conviction_high"]:
            return "high"
        if conviction >= self.cfg["conviction_medium"]:
            return "medium"
        return "low"

    def _should_emit(self, st: TickerState, route: str, now: float, cur_types: set) -> bool:
        # Always emit on a conviction-tier upgrade (e.g., medium -> high).
        if _TIER_RANK[route] > _TIER_RANK.get(st.last_emit_tier, -1):
            return True
        # Emit when a NEW signal type appears since the last alert (meaningful confluence
        # change, e.g. a UW print just confirmed an existing technical alert).
        if cur_types - st.last_emit_types:
            return True
        # Otherwise respect the most permissive cooldown among current signals (dedup).
        cds = [self.cfg["cooldown"].get(t, self.cfg["cooldown"]["default"]) for t in cur_types]
        cd = min(cds) if cds else self.cfg["cooldown"]["default"]
        return (now - st.last_emit_ts) >= cd

    async def _emit(self, symbol: str, route: str, conviction: float,
                    contributing: list[dict], st: TickerState, bias_ok: bool,
                    tags: dict | None = None) -> None:
        ctx = st.ctx or {}
        tags = tags or {}
        primary = contributing[0]["type"] if contributing else ""
        # net sentiment: bearish only if every contributing signal is bearish
        sentiments = {c["sentiment"] for c in contributing}
        sentiment = "BEARISH" if sentiments == {"BEARISH"} else "BULLISH"
        tier = self._classify_tier(symbol)

        alert = {
            "source_type": "realtime_scanner",
            "symbol": symbol,
            "route": route,
            "conviction": conviction,
            "primary": primary,
            "signals": contributing,
            "sentiment": sentiment,
            "tier": tier,
            "bias_ok": bias_ok,
            "premium": bool(tags.get("premium")),
            "flow_confirmed": bool(tags.get("flow_confirmed")),
            "flow_conflict": bool(tags.get("flow_conflict")),
            "demoted_chase": bool(tags.get("demoted_chase")),
            "price": _f(ctx.get("price") or ctx.get("close")),
            "change_pct": _f(ctx.get("change")),
            "rvol": _f(ctx.get("relative_volume_10d_calc")),
            "rsi": _f(ctx.get("RSI")),
            "sector": ctx.get("sector") or "",
            "market_cap": _f(ctx.get("market_cap_basic")),
            "timestamp": time.time(),
        }
        if not self.on_alert:
            log.info("[no sink] %s %s conv=%.2f %s", symbol, route, conviction,
                     ",".join(c["type"] for c in contributing))
            return
        try:
            res = self.on_alert(alert)
            if asyncio.iscoroutine(res):
                await res
        except Exception as ex:
            log.warning("on_alert failed for %s: %s", symbol, ex)

    # ── helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _symbol(row: dict) -> str:
        name = (row.get("name") or "").strip()
        if name:
            return name.upper()
        ticker = (row.get("ticker") or "").strip()
        return ticker.split(":")[-1].upper() if ticker else ""

    @staticmethod
    def _ctx_from_row(symbol: str, row: dict) -> dict:
        keep = ("close", "change", "relative_volume_10d_calc", "RSI",
                "sector", "exchange", "type", "country", "market_cap_basic")
        ctx = {k: row.get(k) for k in keep}
        ctx["price"] = _f(row.get("close"))
        return ctx

    def _passes_bias(self, ctx: dict) -> bool:
        try:
            from src.scanner_runner import _passes_bias
            row = {
                "sector": ctx.get("sector"), "exchange": ctx.get("exchange"),
                "country": ctx.get("country"), "type": ctx.get("type"),
                "market_cap": ctx.get("market_cap_basic"),
                "price": ctx.get("price") or ctx.get("close"),
            }
            ok, _ = _passes_bias(row)
            return ok
        except Exception:
            return True

    def _classify_tier(self, symbol: str) -> str:
        try:
            from src.scanner_runner import classify_tier
            return classify_tier(symbol, self._watch_tiers)
        except Exception:
            return "tier3_radar"

    def _vix_regime(self) -> dict:
        try:
            from src.scanner import _get_vix_regime
            return _get_vix_regime()
        except Exception:
            return {"rel_vol_min": 1.8, "change_big": 5}


__all__ = [
    "BREAKOUT",
    "BREAKOUT_FAMILY",
    "CONGRESS",
    "DARK_POOL",
    "EPISODIC_PIVOT",
    "FIRST_LEG_RECOVERY",
    "FLOW_ACCUMULATION",
    "FLOW_TYPES",
    "GAP_AND_GO",
    "HIGH_52W_BREAKOUT",
    "INSIDER_BUY",
    "MOMENTUM_ACCEL",
    "OPTIONS_FLOW",
    "OVERLAY_TYPES",
    "OVERSOLD_RECLAIM",
    "QULLA_PULLBACK",
    "RVOL_SPIKE",
    "SCAN_FIELDS",
    "SQUEEZE_SETUP",
    "STEALTH_ACCUMULATION",
    "UW_FLOW",
    "VCP_BREAKOUT",
    "RealtimeScanner",
    "TickerState",
]
