"""
Quant Intelligence Engine — Multi-Signal Real-Time Analysis

Upgrades the volume alert engine from single-signal (volume) to
full 17-metric quant analysis per symbol. Produces:

1. Volume spike alerts (existing)
2. Signal score changes (composite 0-10 flips direction)
3. VPIN flow toxicity warnings (informed trading detected)
4. Order flow regime shifts (accumulation ↔ distribution)
5. Momentum breakouts (STRONG_UP / STRONG_DOWN transitions)
6. Mean reversion extremes (z-score beyond ±2)
7. Congressional trade correlation (matches congress buys to live flow)
8. News-driven volume (Alpaca news feed + volume spike = high conviction)

Each symbol runs a lightweight version of the full metric engine.
All signals are combined into a QuantAlert with severity + context.

Architecture:
  - One WebSocket connection to Alpaca (trades for all symbols)
  - Per-symbol metric trackers (VPIN, OFI, momentum, etc.)
  - Alert state machine tracks transitions (not just thresholds)
  - News feed polls every 60s for headline correlation
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Final

try:
    import websockets
except ImportError:
    websockets = None

from ..models.confidence import compute_confidence
from ..models.dark_pool import DarkPoolTracker
from ..models.mean_reversion import MeanReversionTracker
from ..models.momentum import MomentumTracker
from ..models.order_flow import OrderFlowTracker
from ..models.relative_volume import RelativeVolumeTracker
from ..models.signal_score import SignalScorer
from ..models.vpin import VPINTracker
from ..models.vwap import VWAPTracker

# ── Alert Types ────────────────────────────────────────────────────────

@dataclass
class QuantAlert:
    """A multi-signal alert with full context."""
    symbol: str
    timestamp: float
    alert_type: str       # VOLUME_SPIKE, SIGNAL_FLIP, VPIN_WARNING,
                          # FLOW_SHIFT, MOMENTUM_BREAK, MEAN_REV_EXTREME, NEWS_CATALYST
    severity: str         # LOW, MEDIUM, HIGH, CRITICAL
    headline: str         # One-line summary
    details: dict         # Full metric context
    confidence: float     # 0-100 AI confidence score
    direction: str        # BULLISH, BEARISH, NEUTRAL


@dataclass
class SymbolMetrics:
    """Live metric state for a single symbol."""
    # Trackers
    vpin: VPINTracker = field(default_factory=lambda: VPINTracker(bucket_volume=300))
    ofi: OrderFlowTracker = field(default_factory=OrderFlowTracker)
    momentum: MomentumTracker = field(default_factory=MomentumTracker)
    mean_rev: MeanReversionTracker = field(default_factory=MeanReversionTracker)
    rel_vol: RelativeVolumeTracker = field(default_factory=RelativeVolumeTracker)
    vwap: VWAPTracker = field(default_factory=VWAPTracker)
    dark_pool: DarkPoolTracker = field(default_factory=DarkPoolTracker)

    # Price state
    prices: deque = field(default_factory=lambda: deque(maxlen=500))
    volumes: deque = field(default_factory=lambda: deque(maxlen=500))
    signs: deque = field(default_factory=lambda: deque(maxlen=500))
    first_price: float = 0.0
    last_price: float = 0.0
    last_bid: float = 0.0
    last_ask: float = 0.0

    # Volume window (for spike detection)
    window_volume: int = 0
    window_start: float = 0.0
    baseline_volume: float = 100.0

    # Previous states (for transition detection)
    prev_signal_direction: str = "NEUTRAL"
    prev_ofi_trend: str = "NEUTRAL"
    prev_momentum: str = "FLAT"
    prev_vpin_alert: str = "SAFE"

    # Alert cooldowns
    last_alerts: dict = field(default_factory=dict)  # {alert_type: timestamp}

    # Trade counter
    trade_count: int = 0


# ── Severity & Config ──────────────────────────────────────────────────

ALERT_COOLDOWNS = {
    "VOLUME_SPIKE": 30,
    "SIGNAL_FLIP": 120,
    "VPIN_WARNING": 60,
    "FLOW_SHIFT": 120,
    "MOMENTUM_BREAK": 180,
    "MEAN_REV_EXTREME": 120,
    "NEWS_CATALYST": 300,
}


class QuantEngine:
    """Multi-signal quant analysis engine for Discord alerts."""

    WS_URL = "wss://stream.data.alpaca.markets/v2/iex"
    NEWS_WS_URL = "wss://stream.data.alpaca.markets/v1beta1/news"
    WINDOW_SECONDS = 10
    BASELINE_DAYS = 5

    VOLUME_THRESHOLDS: Final[list[tuple[float, str]]] = [
        (5.0, "CRITICAL"), (3.0, "HIGH"), (2.0, "MEDIUM")
    ]

    def __init__(
        self,
        symbols: list[str],
        api_key: str = "",
        api_secret: str = "",
        on_alert: Callable[[QuantAlert], None] | None = None,
        on_news: Callable[[dict], None] | None = None,
    ):
        self.symbols = [s.upper() for s in symbols][:30]
        self.api_key = api_key or os.environ.get("ALPACA_API_KEY", "")
        self.api_secret = api_secret or os.environ.get("ALPACA_API_SECRET", "")
        self.on_alert = on_alert
        self.on_news = on_news  # fires for ALL watchlist news (raw dict)

        # IEX volume calibration — adjusts thresholds based on sample coverage
        self._calibrator = None
        try:
            from src.feeds.volume_calibration import get_calibrator
            self._calibrator = get_calibrator()
        except ImportError:
            pass

        self._metrics: dict[str, SymbolMetrics] = {}
        self._scorer = SignalScorer()
        self._running = False
        self._connected = False
        self._alerts: deque[QuantAlert] = deque(maxlen=500)
        self._news_cache: dict[str, list] = {}
        self._news_last_poll: float = 0

    async def start(self):
        if not websockets:
            raise ImportError("pip install websockets")

        for sym in self.symbols:
            self._metrics[sym] = SymbolMetrics(window_start=time.time())

        await self._load_baselines()
        self._running = True

        # Run IEX volume calibration in background (lightweight, once every 4hrs)
        if self._calibrator:
            try:
                await self._calibrator.calibrate(self.symbols)
            except Exception:
                pass

        await asyncio.gather(
            self._ws_loop(),
            self._news_loop(),
            self._periodic_analysis(),
        )

    def stop(self):
        self._running = False

    # ── WebSocket ──────────────────────────────────────────────────

    async def _ws_loop(self):
        while self._running:
            try:
                async with websockets.connect(self.WS_URL) as ws:
                    await ws.recv()
                    await ws.send(json.dumps({
                        "action": "auth",
                        "key": self.api_key,
                        "secret": self.api_secret,
                    }))
                    auth = json.loads(await ws.recv())
                    if not (isinstance(auth, list) and auth[0].get("msg") == "authenticated"):
                        return

                    await ws.send(json.dumps({
                        "action": "subscribe",
                        "trades": self.symbols,
                        "quotes": self.symbols,
                    }))
                    await ws.recv()
                    self._connected = True

                    async for message in ws:
                        if not self._running:
                            break
                        try:
                            msgs = json.loads(message)
                            if not isinstance(msgs, list):
                                msgs = [msgs]
                            for msg in msgs:
                                if msg.get("T") == "t":
                                    self._on_trade(msg)
                                elif msg.get("T") == "q":
                                    self._on_quote(msg)
                        except Exception:
                            pass
            except Exception:
                self._connected = False
                if self._running:
                    await asyncio.sleep(5)

    def _on_trade(self, msg):
        symbol = msg.get("S", "")
        price = msg.get("p", 0)
        size = msg.get("s", 0)
        if symbol not in self._metrics or price <= 0:
            return

        m = self._metrics[symbol]
        now = time.time()

        if m.first_price <= 0:
            m.first_price = price
        m.last_price = price
        m.trade_count += 1

        # Classify buy/sell
        mid = (m.last_bid + m.last_ask) / 2 if m.last_bid > 0 else price
        is_buy = price >= mid

        # Feed all trackers
        m.vpin.add_trade(size, is_buy)
        m.ofi.add_trade(size, is_buy)
        m.vwap.add_trade(price, size)
        m.rel_vol.add_volume(size)
        m.dark_pool.add_trade(now, price, size, is_buy)
        m.momentum.update(price)
        m.mean_rev.update(price)

        m.prices.append(price)
        m.volumes.append(size)
        m.signs.append(1.0 if is_buy else -1.0)

        # Volume window
        if now - m.window_start >= self.WINDOW_SECONDS:
            self._check_volume_spike(symbol, m, now)

        m.window_volume += size

        # Check metric transitions every 50 trades
        if m.trade_count % 50 == 0:
            self._check_transitions(symbol, m)

    def _on_quote(self, msg):
        symbol = msg.get("S", "")
        if symbol not in self._metrics:
            return
        m = self._metrics[symbol]
        m.last_bid = msg.get("bp", m.last_bid)
        m.last_ask = msg.get("ap", m.last_ask)

    # ── Alert Checks ───────────────────────────────────────────────

    def _check_volume_spike(self, symbol: str, m: SymbolMetrics, now: float):
        vol = m.window_volume
        baseline = max(m.baseline_volume, 1)
        mult = vol / baseline

        m.window_volume = 0
        m.window_start = now

        if vol <= 0 or mult < 2.0:
            return

        severity = "MEDIUM"
        for threshold, sev in self.VOLUME_THRESHOLDS:
            if mult >= threshold:
                severity = sev
                break

        if not self._cooldown_ok(symbol, "VOLUME_SPIKE", now):
            return

        price_chg = (m.last_price / m.first_price - 1) * 100 if m.first_price else 0

        # Compute full confidence score for context
        confidence_data = self._build_confidence_data(symbol, m)
        conf = compute_confidence(confidence_data)

        self._fire(QuantAlert(
            symbol=symbol, timestamp=now,
            alert_type="VOLUME_SPIKE",
            severity=severity,
            headline=f"{mult:.1f}x volume spike on {symbol} @ ${m.last_price:.2f}",
            details={
                "volume": vol, "baseline": int(baseline), "multiplier": round(mult, 1),
                "price": m.last_price, "price_change_pct": round(price_chg, 2),
            },
            confidence=conf.get("score", 50),
            direction=conf.get("direction", "NEUTRAL"),
        ))

    def _check_transitions(self, symbol: str, m: SymbolMetrics):
        """Detect state transitions in metrics — these are the money signals."""
        now = time.time()

        # Compute current metric states
        vpin_r = m.vpin.compute()
        ofi_r = m.ofi.compute()
        mom_r = m.momentum.current
        mr_r = m.mean_rev.current

        confidence_data = self._build_confidence_data(symbol, m)
        conf = compute_confidence(confidence_data)
        conf_score = conf.get("score", 50)
        verdict = conf.get("direction", "NEUTRAL")

        price_chg = (m.last_price / m.first_price - 1) * 100 if m.first_price else 0
        base_details = {
            "price": m.last_price,
            "price_change_pct": round(price_chg, 2),
            "confidence": round(conf_score, 1),
            "verdict": verdict,
        }

        # 1. VPIN warning — informed trading detected
        # Adjust threshold based on IEX coverage (thin data = raise threshold to avoid false positives)
        vpin_threshold_mult = 1.0
        if self._calibrator:
            vpin_threshold_mult = self._calibrator.get_vpin_threshold_adjustment(symbol)

        # ELEVATED = vpin > 0.5, DANGER = vpin > 0.65 (from vpin.py)
        # With calibration: effectively vpin > 0.5*mult, vpin > 0.65*mult
        adjusted_alert = vpin_r.alert_level
        if vpin_threshold_mult > 1.0 and vpin_r.alert_level == "ELEVATED":
            # If threshold raised and VPIN is borderline, downgrade to SAFE
            if vpin_r.vpin < 0.5 * vpin_threshold_mult:
                adjusted_alert = "SAFE"

        if adjusted_alert in ("ELEVATED", "DANGER") and m.prev_vpin_alert == "SAFE":
            if self._cooldown_ok(symbol, "VPIN_WARNING", now):
                self._fire(QuantAlert(
                    symbol=symbol, timestamp=now,
                    alert_type="VPIN_WARNING",
                    severity="HIGH" if vpin_r.alert_level == "DANGER" else "MEDIUM",
                    headline=f"Informed flow detected on {symbol} — VPIN {vpin_r.vpin:.2f}",
                    details={**base_details, "vpin": round(vpin_r.vpin, 3), "vpin_level": vpin_r.alert_level},
                    confidence=conf_score,
                    direction="BEARISH",  # High VPIN = smart money moving, usually bearish
                ))
        m.prev_vpin_alert = vpin_r.alert_level

        # 2. Order flow regime shift — accumulation ↔ distribution
        curr_trend = ofi_r.trend
        if curr_trend != m.prev_ofi_trend and curr_trend in ("ACCUMULATING", "DISTRIBUTING"):
            if self._cooldown_ok(symbol, "FLOW_SHIFT", now):
                direction = "BULLISH" if curr_trend == "ACCUMULATING" else "BEARISH"
                self._fire(QuantAlert(
                    symbol=symbol, timestamp=now,
                    alert_type="FLOW_SHIFT",
                    severity="MEDIUM",
                    headline=f"{symbol} flow shifted to {curr_trend}",
                    details={
                        **base_details,
                        "trend": curr_trend, "prev_trend": m.prev_ofi_trend,
                        "cumulative_delta": round(ofi_r.cumulative_delta, 0),
                    },
                    confidence=conf_score,
                    direction=direction,
                ))
        m.prev_ofi_trend = curr_trend

        # 3. Momentum breakout — strong directional move
        curr_mom = mom_r.signal
        if curr_mom in ("STRONG_UP", "STRONG_DOWN") and m.prev_momentum not in ("STRONG_UP", "STRONG_DOWN"):
            if self._cooldown_ok(symbol, "MOMENTUM_BREAK", now):
                direction = "BULLISH" if curr_mom == "STRONG_UP" else "BEARISH"
                self._fire(QuantAlert(
                    symbol=symbol, timestamp=now,
                    alert_type="MOMENTUM_BREAK",
                    severity="HIGH",
                    headline=f"{symbol} momentum breakout — {curr_mom.replace('_', ' ')}",
                    details={**base_details, "momentum": curr_mom, "prev_momentum": m.prev_momentum},
                    confidence=conf_score,
                    direction=direction,
                ))
        m.prev_momentum = curr_mom

        # 4. Mean reversion extreme — z-score beyond ±2
        z = mr_r.composite_z if hasattr(mr_r, 'composite_z') else 0
        if abs(z) >= 2.0:
            if self._cooldown_ok(symbol, "MEAN_REV_EXTREME", now):
                direction = "BULLISH" if z < -2 else "BEARISH"  # Contrarian
                self._fire(QuantAlert(
                    symbol=symbol, timestamp=now,
                    alert_type="MEAN_REV_EXTREME",
                    severity="MEDIUM",
                    headline=f"{symbol} z-score {z:+.1f} — mean reversion setup",
                    details={**base_details, "z_score": round(z, 2), "signal": mr_r.signal},
                    confidence=conf_score,
                    direction=direction,
                ))

    def _build_confidence_data(self, symbol: str, m: SymbolMetrics) -> dict:
        """Build metric dict for the confidence scorer."""
        vpin_r = m.vpin.compute()
        ofi_r = m.ofi.compute()
        vwap_r = m.vwap.compute(m.last_price) if m.last_price > 0 else None
        rv_r = m.rel_vol.compute()
        mom_r = m.momentum.current
        mr_r = m.mean_rev.current
        dp_r = m.dark_pool.compute()

        # Keys must match _SIGNAL_DEFS in confidence.py:
        #   vpin, order_flow, dark_pool, gex, iv_percentile,
        #   put_call_ratio, vwap_distance, momentum, mean_reversion,
        #   relative_volume, kyle_lambda
        #
        # Values must be numeric where the scorer expects numeric.
        # Momentum: normalized float (>1 = strong up, <-1 = strong down)
        # Mean reversion: z-score float
        mom_value = 0.0
        if mom_r:
            signal_map = {"STRONG_UP": 2.0, "UP": 0.5, "FLAT": 0.0, "DOWN": -0.5, "STRONG_DOWN": -2.0}
            mom_value = signal_map.get(mom_r.signal, 0.0)

        mr_value = 0.0
        if mr_r and hasattr(mr_r, 'composite_z'):
            mr_value = mr_r.composite_z

        # Dark pool: scorer expects numeric [-5, +5]
        dp_value = 0.0
        if dp_r:
            side_map = {"BUY": 2.5, "SELL": -2.5, "NONE": 0.0}
            dp_value = side_map.get(dp_r.dominant_side, 0.0)
            if hasattr(dp_r, 'imbalance'):
                dp_value = dp_r.imbalance  # use raw imbalance if available

        # VWAP: scorer expects numeric distance (% from VWAP)
        vwap_value = 0.0
        if vwap_r:
            pos_map = {"ABOVE": 1.0, "BELOW": -1.0, "AT": 0.0}
            vwap_value = pos_map.get(vwap_r.price_vs_vwap, 0.0)
            if hasattr(vwap_r, 'distance_pct'):
                vwap_value = vwap_r.distance_pct

        return {
            "vpin": vpin_r.vpin if vpin_r else 0.5,
            "order_flow": ofi_r.cumulative_delta if ofi_r else 0,
            "dark_pool": dp_value,
            "gex": None,  # no live options chain in WebSocket mode
            "iv_percentile": None,
            "put_call_ratio": None,
            "vwap_distance": vwap_value,
            "momentum": mom_value,
            "mean_reversion": mr_value,
            "relative_volume": rv_r.relative_volume if rv_r else 1.0,
            "kyle_lambda": None,
        }

    # ── News WebSocket Stream ─────────────────────────────────────
    # Replaced REST polling (60s delay) with real-time WebSocket.
    # Headlines arrive instantly — we cross-reference with live
    # volume data already flowing from the trade stream.

    async def _news_loop(self):
        """Connect to Alpaca news WebSocket and process headlines in real-time."""
        while self._running:
            try:
                async with websockets.connect(self.NEWS_WS_URL) as ws:
                    # Auth — same creds, different endpoint
                    await ws.recv()  # welcome
                    await ws.send(json.dumps({
                        "action": "auth",
                        "key": self.api_key,
                        "secret": self.api_secret,
                    }))
                    auth = json.loads(await ws.recv())
                    if not (isinstance(auth, list) and auth[0].get("msg") == "authenticated"):
                        await asyncio.sleep(5)
                        continue

                    # Subscribe to all news — filter client-side to our symbols
                    # (Alpaca news WS doesn't support per-ticker subscription)
                    await ws.send(json.dumps({
                        "action": "subscribe", "news": ["*"],
                    }))
                    await ws.recv()  # sub confirmation

                    async for raw in ws:
                        if not self._running:
                            break
                        try:
                            msgs = json.loads(raw)
                            if not isinstance(msgs, list):
                                msgs = [msgs]
                            for msg in msgs:
                                if msg.get("T") == "n":
                                    self._handle_news(msg)
                        except Exception:
                            pass

            except Exception:
                if self._running:
                    await asyncio.sleep(5)  # reconnect backoff

    def _handle_news(self, msg: dict):
        """Process a real-time news message and correlate with volume.

        News msg format:
          {"T":"n", "id":123, "headline":"...", "summary":"...",
           "author":"...", "created_at":"...", "url":"...",
           "symbols":["AAPL"], "source":"benzinga"}
        """
        news_symbols = [s.upper() for s in msg.get("symbols", [])]
        watched = set(self.symbols)
        relevant = [s for s in news_symbols if s in watched]
        if not relevant:
            return

        headline = msg.get("headline", "").strip()
        if not headline:
            return

        # Fire raw news callback for ALL watchlist hits (news feed channel)
        # This is separate from the quant alert — it fires regardless of volume
        if self.on_news:
            try:
                self.on_news({
                    "headline": headline,
                    "summary": msg.get("summary", ""),
                    "source": msg.get("source", msg.get("author", "unknown")),
                    "url": msg.get("url", ""),
                    "symbols": relevant,
                    "created_at": msg.get("created_at", ""),
                    "timestamp": time.time(),
                })
            except Exception:
                pass

        now = time.time()
        for sym in relevant:
            if not self._cooldown_ok(sym, "NEWS_CATALYST", now):
                continue

            m = self._metrics.get(sym)
            if not m:
                continue

            baseline = max(m.baseline_volume, 1)
            recent_vol = m.window_volume
            mult = recent_vol / baseline
            price_chg = (m.last_price / m.first_price - 1) * 100 if m.first_price else 0

            # Always fire for watched tickers — severity scales with volume
            if mult >= 3.0:
                severity = "HIGH"
                confidence = 75
            elif mult >= 1.5:
                severity = "MEDIUM"
                confidence = 60
            else:
                # News without volume confirmation — still useful, lower priority
                severity = "LOW"
                confidence = 40

            self._fire(QuantAlert(
                symbol=sym, timestamp=now,
                alert_type="NEWS_CATALYST",
                severity=severity,
                headline=f"{sym} news: {headline[:80]}",
                details={
                    "news_headline": headline[:200],
                    "news_summary": msg.get("summary", "")[:300],
                    "news_source": msg.get("source", msg.get("author", "unknown")),
                    "news_url": msg.get("url", ""),
                    "volume_multiplier": round(mult, 1),
                    "price": m.last_price,
                    "price_change_pct": round(price_chg, 2),
                },
                confidence=confidence,
                direction="BULLISH" if price_chg > 1 else "BEARISH" if price_chg < -1 else "NEUTRAL",
            ))

    # ── Periodic Deep Analysis ─────────────────────────────────────

    async def _periodic_analysis(self):
        """Run deeper analysis every 30s — check congress, signal flips."""
        while self._running:
            await asyncio.sleep(30)
            if not self._connected:
                continue

            now = time.time()

            for sym, m in self._metrics.items():
                if m.trade_count < 20:
                    continue  # Not enough data

                # Signal direction flip (composite score changed direction)
                conf = compute_confidence(self._build_confidence_data(sym, m))
                verdict = conf.get("direction", "NEUTRAL")
                score = conf.get("score", 50)

                if verdict != m.prev_signal_direction and verdict != "NEUTRAL":
                    if m.prev_signal_direction != "NEUTRAL":
                        if self._cooldown_ok(sym, "SIGNAL_FLIP", now):
                            price_chg = (m.last_price / m.first_price - 1) * 100 if m.first_price else 0
                            self._fire(QuantAlert(
                                symbol=sym, timestamp=now,
                                alert_type="SIGNAL_FLIP",
                                severity="HIGH",
                                headline=f"{sym} signal flipped {m.prev_signal_direction} → {verdict} (score: {score:.0f})",
                                details={
                                    "prev_direction": m.prev_signal_direction,
                                    "new_direction": verdict,
                                    "score": round(score, 1),
                                    "price": m.last_price,
                                    "price_change_pct": round(price_chg, 2),
                                },
                                confidence=score,
                                direction=verdict,
                            ))
                    m.prev_signal_direction = verdict

    # ── Utilities ──────────────────────────────────────────────────

    def _cooldown_ok(self, symbol: str, alert_type: str, now: float) -> bool:
        m = self._metrics.get(symbol)
        if not m:
            return False
        key = alert_type
        cooldown = ALERT_COOLDOWNS.get(alert_type, 60)
        if now - m.last_alerts.get(key, 0) < cooldown:
            return False
        m.last_alerts[key] = now
        return True

    def _fire(self, alert: QuantAlert):
        self._alerts.append(alert)
        if self.on_alert:
            self.on_alert(alert)

    def get_status(self) -> dict:
        now = time.time()
        symbols = {}
        for sym, m in self._metrics.items():
            vpin_r = m.vpin.compute()
            ofi_r = m.ofi.compute()
            mom_r = m.momentum.current
            conf = compute_confidence(self._build_confidence_data(sym, m))

            price_chg = (m.last_price / m.first_price - 1) * 100 if m.first_price else 0
            mult = m.window_volume / max(m.baseline_volume, 1)

            symbols[sym] = {
                "symbol": sym,
                "price": m.last_price,
                "price_change": round(price_chg, 2),
                "volume_mult": round(mult, 2),
                "vpin": round(vpin_r.vpin, 3) if vpin_r else 0,
                "vpin_level": vpin_r.alert_level if vpin_r else "N/A",
                "flow": ofi_r.trend if ofi_r else "N/A",
                "momentum": mom_r.signal if mom_r else "N/A",
                "confidence": round(conf.get("score", 50), 1),
                "verdict": conf.get("direction", "NEUTRAL"),
                "trades": m.trade_count,
            }

        return {
            "connected": self._connected,
            "symbols": symbols,
            "alert_count": len(self._alerts),
            "recent_alerts": [
                {
                    "symbol": a.symbol, "type": a.alert_type,
                    "severity": a.severity, "headline": a.headline,
                    "direction": a.direction, "confidence": round(a.confidence, 1),
                    "timestamp": a.timestamp,
                    "age_seconds": int(now - a.timestamp),
                }
                for a in list(self._alerts)[-20:]
            ],
        }

    async def _load_baselines(self):
        """Fetch historical volume baselines."""
        try:
            from alpaca.data.historical import StockHistoricalDataClient
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

            client = StockHistoricalDataClient(self.api_key, self.api_secret)
            end = datetime.now() - timedelta(minutes=20)
            start = end - timedelta(days=self.BASELINE_DAYS)

            request = StockBarsRequest(
                symbol_or_symbols=self.symbols,
                timeframe=TimeFrame(1, TimeFrameUnit.Minute),
                start=start, end=end, feed="sip",
            )
            bars = client.get_stock_bars(request)

            for sym in self.symbols:
                if sym not in bars:
                    continue
                volumes = [float(b.volume) for b in bars[sym] if b.volume > 0]
                if volumes:
                    avg = sum(volumes) / len(volumes)
                    self._metrics[sym].baseline_volume = avg * (self.WINDOW_SECONDS / 60)

        except Exception as e:
            print(f"  Baseline load error: {e}")
