"""
Macro Regime Tracker — Real-time monitoring of macro factors with cascade alerts.

Tracks: VIX, Oil (CL), Gold (GC), Silver (SI), 10Y Treasury, US Dollar (DXY)
Detects significant moves and propagates them through the knowledge graph
to predict downstream sector effects before they happen.

Specific signals:
- Gold/silver/oil direction predictions
- Defense sector based on geopolitical tension
- Sector rotation (risk-on vs risk-off)
- "About to move" alerts when upstream triggered but downstream hasn't reacted
"""

import time
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass, field, asdict
from collections import deque


# Macro symbols and their graph node mappings
MACRO_TICKERS = {
    '^VIX': 'VIX',
    'CL=F': 'OIL',
    'GC=F': 'GOLD',
    'SI=F': 'SILVER',
    '^TNX': 'TREASURY_10Y',
    'DX-Y.NYB': 'USD',
}

# Commodities + Futures
COMMODITY_TICKERS = {
    'GC=F': {'name': 'Gold', 'node': 'GOLD', 'category': 'precious_metals'},
    'SI=F': {'name': 'Silver', 'node': 'SILVER', 'category': 'precious_metals'},
    'PL=F': {'name': 'Platinum', 'node': 'PLATINUM', 'category': 'precious_metals'},
    'HG=F': {'name': 'Copper', 'node': 'COPPER', 'category': 'industrial_metals'},
    'CL=F': {'name': 'Crude Oil (WTI)', 'node': 'OIL', 'category': 'energy'},
    'BZ=F': {'name': 'Brent Crude', 'node': 'BRENT', 'category': 'energy'},
    'NG=F': {'name': 'Natural Gas', 'node': 'NATGAS', 'category': 'energy'},
    'RB=F': {'name': 'Gasoline', 'node': 'GASOLINE', 'category': 'energy'},
    'ZC=F': {'name': 'Corn', 'node': 'CORN', 'category': 'agriculture'},
    'ZW=F': {'name': 'Wheat', 'node': 'WHEAT', 'category': 'agriculture'},
    'ZS=F': {'name': 'Soybeans', 'node': 'SOYBEANS', 'category': 'agriculture'},
    'KC=F': {'name': 'Coffee', 'node': 'COFFEE', 'category': 'agriculture'},
    'SB=F': {'name': 'Sugar', 'node': 'SUGAR', 'category': 'agriculture'},
    'CC=F': {'name': 'Cocoa', 'node': 'COCOA', 'category': 'agriculture'},
    'CT=F': {'name': 'Cotton', 'node': 'COTTON', 'category': 'agriculture'},
    'LE=F': {'name': 'Live Cattle', 'node': 'CATTLE', 'category': 'livestock'},
    'LBS=F': {'name': 'Lumber', 'node': 'LUMBER', 'category': 'industrial'},
}

# Futures (index + rates + crypto)
FUTURES_TICKERS = {
    'ES=F': {'name': 'S&P 500', 'node': 'SP500', 'category': 'index'},
    'NQ=F': {'name': 'Nasdaq 100', 'node': 'NASDAQ', 'category': 'index'},
    'YM=F': {'name': 'Dow Jones', 'node': 'DOW', 'category': 'index'},
    'RTY=F': {'name': 'Russell 2000', 'node': 'RUSSELL', 'category': 'index'},
    'ZN=F': {'name': '10Y Treasury', 'node': 'TREASURY_10Y', 'category': 'rates'},
    'ZB=F': {'name': '30Y Bond', 'node': 'BOND_30Y', 'category': 'rates'},
    '6E=F': {'name': 'Euro FX', 'node': 'EURUSD', 'category': 'forex'},
    '6J=F': {'name': 'Japanese Yen', 'node': 'USDJPY', 'category': 'forex'},
    '6B=F': {'name': 'British Pound', 'node': 'GBPUSD', 'category': 'forex'},
}

# Sector ETFs for rotation tracking
SECTOR_ETFS = {
    'XLK': 'TECH',
    'XLF': 'FINANCE',
    'XLE': 'ENERGY',
    'XLV': 'HEALTHCARE',
    'XLI': 'INDUSTRIAL',
    'XLU': 'UTILITIES',
    'XLRE': 'REALESTATE',
    'XLY': 'CONSUMER',
    'ITA': 'DEFENSE',
}


@dataclass
class MacroNodeState:
    """Current state of a macro node."""
    node_id: str
    name: str
    ticker: str
    price: float
    change_1h: float       # % change
    change_1d: float
    change_1w: float
    status: str            # stable, moving, significant
    direction: str         # up, down, flat
    last_updated: str


@dataclass
class CascadeAlert:
    """A predicted downstream effect from a macro move."""
    source_node: str
    source_name: str
    source_change: float
    target_node: str
    target_name: str
    predicted_impact: float   # expected % impact
    lag_hours: float          # hours until effect expected
    time_remaining: float     # hours until cascade hits (0 = already hit)
    status: str               # pending, active, expired
    relationship: str


@dataclass
class PredictiveSignal:
    """A 'this is about to move' signal."""
    ticker: str
    name: str
    direction: str          # up, down
    confidence: float       # 0-1
    reasoning: str
    trigger: str            # what caused this prediction
    category: str           # commodity, sector, macro


@dataclass
class MacroRegimeSignal:
    """A macro-level regime indicator."""
    name: str
    value: float
    signal: str  # 'RISK_ON', 'RISK_OFF', 'NEUTRAL', 'WARNING'
    description: str
    severity: int  # 0-10
    details: Dict = field(default_factory=dict)


# Additional tickers for regime signal computation
REGIME_TICKERS = {
    '^VIX': 'VIX',
    '^VIX3M': 'VIX3M',       # 3-month VIX for term structure
    '^TNX': 'TREASURY_10Y',   # 10-year yield
    '^IRX': 'TREASURY_3M',    # 3-month yield (for yield curve)
    'HYG': 'HIGH_YIELD',      # High yield bond ETF
    'LQD': 'INV_GRADE',       # Investment grade bond ETF
    'TLT': 'LONG_BONDS',      # Long-term treasuries
}


class MacroRegimeTracker:
    """
    Monitors macro factors and generates cascade/predictive alerts.
    """

    SIGNIFICANT_THRESHOLD = 1.5  # % change to trigger cascade analysis

    def __init__(self):
        self.node_states: Dict[str, MacroNodeState] = {}
        self.cascade_alerts: List[CascadeAlert] = []
        self.predictive_signals: List[PredictiveSignal] = []
        self.sector_data: Dict[str, float] = {}
        self.commodity_data: List[Dict] = []
        self.futures_data: List[Dict] = []
        self._price_history: Dict[str, deque] = {}
        self._last_update = 0

        # News intelligence
        self.news_events: List[Dict] = []
        self._news_engine = None

        # Regime signals
        self.regime_signals: List[MacroRegimeSignal] = []
        self._regime_data: Dict[str, any] = {}  # cached regime ticker data
        self._sector_daily_data = None  # cached 1y daily sector data for breadth/hindenburg

    def update(self) -> Dict:
        """
        Fetch latest data and compute all signals.
        Returns full state dict for API/WebSocket.
        """
        self._fetch_macro_data()
        self._fetch_commodity_data()
        self._fetch_sector_data()
        self._fetch_regime_data()
        self._poll_news()
        self._detect_significant_moves()
        self._apply_news_to_graph()
        self._generate_predictive_signals()
        self._expire_old_alerts()
        self.regime_signals = self.compute_regime_signals()

        self._last_update = time.time()

        return self.to_dict()

    def _fetch_macro_data(self):
        """Fetch current prices for all macro tickers."""
        try:
            import yfinance as yf

            tickers_str = " ".join(MACRO_TICKERS.keys())
            data = yf.download(tickers_str, period="5d", interval="1h",
                             progress=False, threads=True)

            if data.empty:
                return

            for ticker, node_id in MACRO_TICKERS.items():
                try:
                    if isinstance(data.columns, type(data.columns)) and hasattr(data, 'xs'):
                        # Multi-ticker format
                        close = data['Close'][ticker].dropna()
                    else:
                        close = data['Close'].dropna()

                    if close.empty:
                        continue

                    current = float(close.iloc[-1])

                    # Calculate changes
                    change_1h = 0
                    change_1d = 0
                    change_1w = 0

                    if len(close) >= 2:
                        change_1h = (current / float(close.iloc[-2]) - 1) * 100
                    if len(close) >= 7:
                        change_1d = (current / float(close.iloc[-7]) - 1) * 100
                    if len(close) >= 35:
                        change_1w = (current / float(close.iloc[-35]) - 1) * 100
                    elif len(close) >= 7:
                        change_1w = change_1d

                    # Track history for volatility
                    if node_id not in self._price_history:
                        self._price_history[node_id] = deque(maxlen=100)
                    self._price_history[node_id].append(current)

                    # Determine status
                    max_change = max(abs(change_1h), abs(change_1d))
                    if max_change > self.SIGNIFICANT_THRESHOLD * 2:
                        status = 'significant'
                    elif max_change > self.SIGNIFICANT_THRESHOLD:
                        status = 'moving'
                    else:
                        status = 'stable'

                    direction = 'up' if change_1d > 0.1 else 'down' if change_1d < -0.1 else 'flat'

                    node_name = {
                        'VIX': 'VIX', 'OIL': 'Crude Oil', 'GOLD': 'Gold',
                        'SILVER': 'Silver', 'TREASURY_10Y': '10Y Yield', 'USD': 'US Dollar',
                    }.get(node_id, node_id)

                    self.node_states[node_id] = MacroNodeState(
                        node_id=node_id,
                        name=node_name,
                        ticker=ticker,
                        price=round(current, 2),
                        change_1h=round(change_1h, 2),
                        change_1d=round(change_1d, 2),
                        change_1w=round(change_1w, 2),
                        status=status,
                        direction=direction,
                        last_updated=time.strftime("%H:%M:%S"),
                    )
                except Exception:
                    continue
        except Exception:
            pass

    def _fetch_sector_data(self):
        """Fetch sector ETF performance for rotation analysis."""
        try:
            import yfinance as yf
            tickers_str = " ".join(SECTOR_ETFS.keys())
            data = yf.download(tickers_str, period="5d", interval="1d",
                             progress=False, threads=True)
            if data.empty:
                return

            for ticker, sector in SECTOR_ETFS.items():
                try:
                    close = data['Close'][ticker].dropna()
                    if len(close) >= 2:
                        change = (float(close.iloc[-1]) / float(close.iloc[-2]) - 1) * 100
                        self.sector_data[sector] = round(change, 2)
                except Exception:
                    continue
        except Exception:
            pass

    def _fetch_commodity_data(self):
        """Fetch all commodities and futures prices."""
        try:
            import yfinance as yf

            all_tickers = {**COMMODITY_TICKERS, **FUTURES_TICKERS}
            tickers_str = " ".join(all_tickers.keys())
            data = yf.download(tickers_str, period="5d", interval="1d",
                             progress=False, threads=True)

            if data.empty:
                return

            commodities = []
            futures = []

            for ticker, info in all_tickers.items():
                try:
                    close = data['Close'][ticker].dropna()
                    if len(close) < 1:
                        continue

                    price = float(close.iloc[-1])
                    change_1d = round((price / float(close.iloc[-2]) - 1) * 100, 2) if len(close) >= 2 else 0.0
                    change_1w = round((price / float(close.iloc[0]) - 1) * 100, 2) if len(close) >= 3 else change_1d

                    entry = {
                        'ticker': ticker,
                        'name': info['name'],
                        'node': info['node'],
                        'category': info['category'],
                        'price': round(price, 2),
                        'change_1d': change_1d,
                        'change_1w': change_1w,
                        'status': 'significant' if abs(change_1d) > 3 else 'moving' if abs(change_1d) > 1.5 else 'stable',
                    }

                    # Also add to node_states for graph rendering
                    node_id = info['node']
                    if node_id not in self.node_states:
                        self.node_states[node_id] = MacroNodeState(
                            node_id=node_id, name=info['name'], ticker=ticker,
                            price=price, change_1h=0, change_1d=change_1d,
                            change_1w=change_1w, status=entry['status'],
                            direction='up' if change_1d > 0.1 else 'down' if change_1d < -0.1 else 'flat',
                            last_updated=time.strftime("%H:%M:%S"),
                        )

                    if ticker in COMMODITY_TICKERS:
                        commodities.append(entry)
                    else:
                        futures.append(entry)
                except Exception:
                    continue

            self.commodity_data = sorted(commodities, key=lambda x: abs(x['change_1d']), reverse=True)
            self.futures_data = sorted(futures, key=lambda x: abs(x['change_1d']), reverse=True)

        except Exception:
            pass

    def _detect_significant_moves(self):
        """When a macro node moves significantly, compute cascade effects."""
        try:
            from src.agents.knowledge_graph import build_market_graph
        except ImportError:
            return

        graph = build_market_graph()

        # Add SILVER and DEFENSE nodes if not present
        if 'SILVER' not in graph.nodes:
            graph.add_node('SILVER', 'Silver', 'macro')
            graph.add_edge('SILVER', 'GOLD', 'correlation', 0.85)
            graph.add_edge('USD', 'SILVER', 'inverse_correlation', -0.6, lag_ticks=1)
        if 'DEFENSE' not in graph.nodes:
            graph.add_node('DEFENSE', 'Defense Sector', 'sector')
            graph.add_edge('GEOPOLITICAL', 'DEFENSE', 'positive_correlation', 0.5, lag_ticks=2)

        new_cascades = []

        for node_id, state in self.node_states.items():
            if state.status not in ('moving', 'significant'):
                continue

            # Map the change to a shock value
            shock = state.change_1d / 100  # convert % to decimal

            effects = graph.get_cascade_effects(node_id, shock)

            for effect in effects:
                if abs(effect.impact) < 0.005:
                    continue

                lag_hours = effect.delay * 1.0  # 1 lag_tick ≈ 1 hour

                cascade = CascadeAlert(
                    source_node=node_id,
                    source_name=state.name,
                    source_change=state.change_1d,
                    target_node=effect.target,
                    target_name=effect.target_name,
                    predicted_impact=round(effect.impact * 100, 2),
                    lag_hours=lag_hours,
                    time_remaining=max(0, lag_hours),  # simplified
                    status='pending' if lag_hours > 0 else 'active',
                    relationship=' → '.join(effect.relationship_chain),
                )
                new_cascades.append(cascade)

        self.cascade_alerts = new_cascades[:20]  # keep top 20

    def _generate_predictive_signals(self):
        """Generate 'about to move' signals from macro state."""
        signals = []

        # Gold/Silver direction from USD and VIX
        usd = self.node_states.get('USD')
        vix = self.node_states.get('VIX')
        gold = self.node_states.get('GOLD')
        silver = self.node_states.get('SILVER')
        oil = self.node_states.get('OIL')

        if usd and gold:
            if usd.direction == 'down' and usd.status in ('moving', 'significant'):
                signals.append(PredictiveSignal(
                    ticker='GC=F', name='Gold',
                    direction='up', confidence=0.7,
                    reasoning=f'USD weakening ({usd.change_1d:+.1f}%) — gold typically rises',
                    trigger=f'USD {usd.change_1d:+.1f}%',
                    category='commodity',
                ))
            if usd.direction == 'up' and usd.status in ('moving', 'significant'):
                signals.append(PredictiveSignal(
                    ticker='GC=F', name='Gold',
                    direction='down', confidence=0.6,
                    reasoning=f'USD strengthening ({usd.change_1d:+.1f}%) — headwind for gold',
                    trigger=f'USD {usd.change_1d:+.1f}%',
                    category='commodity',
                ))

        if vix and vix.status in ('moving', 'significant'):
            if vix.direction == 'up':
                signals.append(PredictiveSignal(
                    ticker='^VIX', name='Volatility Spike',
                    direction='up', confidence=0.8,
                    reasoning=f'VIX surging ({vix.change_1d:+.1f}%) — expect risk-off: tech down, gold up, utilities up',
                    trigger=f'VIX {vix.change_1d:+.1f}%',
                    category='macro',
                ))

        # Oil → Energy sector
        if oil and oil.status in ('moving', 'significant'):
            energy_change = self.sector_data.get('ENERGY', 0)
            if oil.direction == 'up' and energy_change < oil.change_1d * 0.5:
                signals.append(PredictiveSignal(
                    ticker='XLE', name='Energy Sector',
                    direction='up', confidence=0.65,
                    reasoning=f'Oil up {oil.change_1d:+.1f}% but energy ETF lagging — expect catchup',
                    trigger=f'Oil {oil.change_1d:+.1f}%',
                    category='sector',
                ))

        # Defense signal from VIX + Oil + Gold all up (geopolitical tension pattern)
        if (vix and oil and gold and
            vix.direction == 'up' and oil.direction == 'up' and gold.direction == 'up'):
            signals.append(PredictiveSignal(
                ticker='ITA', name='Defense Sector',
                direction='up', confidence=0.6,
                reasoning='VIX + Oil + Gold all rising — geopolitical tension pattern favors defense',
                trigger='Triple risk signal',
                category='sector',
            ))

        # Sector rotation: defensive vs cyclical
        defensive = ['UTILITIES', 'HEALTHCARE']
        cyclical = ['TECH', 'CONSUMER']
        def_avg = np.mean([self.sector_data.get(s, 0) for s in defensive]) if self.sector_data else 0
        cyc_avg = np.mean([self.sector_data.get(s, 0) for s in cyclical]) if self.sector_data else 0

        if def_avg - cyc_avg > 0.5:
            signals.append(PredictiveSignal(
                ticker='SPY', name='Risk-Off Rotation',
                direction='down', confidence=0.55,
                reasoning=f'Defensive sectors outperforming cyclicals by {def_avg - cyc_avg:.1f}% — risk-off positioning',
                trigger='Sector rotation',
                category='macro',
            ))
        elif cyc_avg - def_avg > 0.5:
            signals.append(PredictiveSignal(
                ticker='SPY', name='Risk-On Rotation',
                direction='up', confidence=0.55,
                reasoning=f'Cyclicals outperforming defensives by {cyc_avg - def_avg:.1f}% — risk-on positioning',
                trigger='Sector rotation',
                category='macro',
            ))

        self.predictive_signals = signals

    def _poll_news(self):
        """Poll news sources and classify headlines."""
        try:
            if self._news_engine is None:
                from .news_intelligence import NewsIntelligence
                self._news_engine = NewsIntelligence()

            new_events = self._news_engine.poll()
            self.news_events = self._news_engine.get_recent(30)

            if new_events:
                # Generate predictive signals from breaking news
                for event in new_events:
                    if event.urgency == 'breaking' and event.affected_nodes:
                        for node_id in event.affected_nodes[:2]:
                            node_name = {
                                'GEOPOLITICAL': 'Geopolitical Tension', 'OIL': 'Oil',
                                'GOLD': 'Gold', 'DEFENSE': 'Defense', 'VIX': 'Volatility',
                                'FED_RATES': 'Fed Rates', 'CHINA': 'China',
                                'TARIFFS': 'Trade Policy', 'RECESSION': 'Recession Risk',
                            }.get(node_id, node_id)

                            direction = 'up' if event.sentiment == 'bullish' else 'down'
                            if node_id in ('VIX', 'GOLD') and event.sentiment == 'bearish':
                                direction = 'up'  # fear = VIX up, gold up

                            self.predictive_signals.append(PredictiveSignal(
                                ticker='',
                                name=node_name,
                                direction=direction,
                                confidence=event.confidence,
                                reasoning=f"BREAKING: {event.headline[:100]}",
                                trigger=f"News: {event.source}",
                                category='news',
                            ))
        except Exception:
            pass

    def _apply_news_to_graph(self):
        """Apply news-driven shocks to the knowledge graph cascade engine."""
        if not self.news_events:
            return

        try:
            from src.agents.knowledge_graph import build_market_graph
            graph = build_market_graph()

            # Add SILVER and DEFENSE
            if 'SILVER' not in graph.nodes:
                graph.add_node('SILVER', 'Silver', 'macro')
                graph.add_edge('SILVER', 'GOLD', 'correlation', 0.85)
                graph.add_edge('USD', 'SILVER', 'inverse_correlation', -0.6, lag_ticks=1)
            if 'DEFENSE' not in graph.nodes:
                graph.add_node('DEFENSE', 'Defense Sector', 'sector')
                graph.add_edge('GEOPOLITICAL', 'DEFENSE', 'positive_correlation', 0.5, lag_ticks=2)

            # Recent breaking/developing news with significant shock
            recent_shocks = [
                e for e in self.news_events
                if e.get('urgency') in ('breaking', 'developing')
                and abs(e.get('shock_magnitude', 0)) > 0.2
            ]

            for event in recent_shocks[-5:]:  # top 5 most recent
                for node_id in event.get('affected_nodes', [])[:2]:
                    if node_id not in graph.nodes:
                        continue

                    effects = graph.get_cascade_effects(node_id, event['shock_magnitude'])

                    # Log cascade predictions for validation
                    try:
                        from src.feeds.passive_intel import get_intel
                        from dataclasses import asdict
                        intel = get_intel()
                        intel.log_cascade(
                            source_node=node_id,
                            shock=event['shock_magnitude'],
                            effects=[asdict(e) for e in effects],
                            headline=event.get('headline', ''),
                            graph=graph,
                        )
                    except Exception:
                        pass

                    for effect in effects[:5]:
                        if abs(effect.impact) < 0.01:
                            continue

                        cascade = CascadeAlert(
                            source_node=node_id,
                            source_name=event.get('summary', node_id),
                            source_change=event['shock_magnitude'] * 100,
                            target_node=effect.target,
                            target_name=effect.target_name,
                            predicted_impact=round(effect.impact * 100, 2),
                            lag_hours=effect.delay * 1.0,
                            time_remaining=max(0, effect.delay * 1.0),
                            status='news_driven',
                            relationship=f"News: {event.get('headline', '')[:60]}",
                        )
                        # Avoid duplicates
                        existing = {(c.source_node, c.target_node) for c in self.cascade_alerts}
                        if (cascade.source_node, cascade.target_node) not in existing:
                            self.cascade_alerts.append(cascade)
        except Exception:
            pass

    def _expire_old_alerts(self):
        """Remove cascade alerts that are too old."""
        # Keep top 20 by impact magnitude
        self.cascade_alerts = sorted(
            self.cascade_alerts, key=lambda c: abs(c.predicted_impact), reverse=True
        )[:20]

    # ── Regime Signal Methods ────────────────────────────────────────────

    def _fetch_regime_data(self):
        """Fetch regime-specific tickers (VIX3M, IRX, HYG, LQD, TLT) and 1y sector data."""
        try:
            import yfinance as yf

            # Fetch regime tickers — short-term for current values
            regime_only = {k: v for k, v in REGIME_TICKERS.items()
                          if k not in MACRO_TICKERS}  # avoid re-fetching ^VIX, ^TNX
            if regime_only:
                tickers_str = " ".join(regime_only.keys())
                data = yf.download(tickers_str, period="1mo", interval="1d",
                                   progress=False, threads=True)
                if not data.empty:
                    for ticker, label in regime_only.items():
                        try:
                            if len(regime_only) > 1:
                                close = data['Close'][ticker].dropna()
                            else:
                                close = data['Close'].dropna()
                            if not close.empty:
                                self._regime_data[label] = {
                                    'current': float(close.iloc[-1]),
                                    'series': close,
                                }
                        except Exception:
                            continue

            # Also stash VIX and TNX from node_states if available
            vix_state = self.node_states.get('VIX')
            if vix_state:
                self._regime_data['VIX'] = {'current': vix_state.price}
            tnx_state = self.node_states.get('TREASURY_10Y')
            if tnx_state:
                self._regime_data['TREASURY_10Y'] = {'current': tnx_state.price}

            # Fetch 1-year daily data for sector ETFs (for breadth + Hindenburg)
            sector_tickers = " ".join(SECTOR_ETFS.keys())
            sector_1y = yf.download(sector_tickers, period="1y", interval="1d",
                                     progress=False, threads=True)
            if not sector_1y.empty:
                self._sector_daily_data = sector_1y

        except Exception:
            pass

    def compute_regime_signals(self) -> List[MacroRegimeSignal]:
        """Compute all macro regime signals. Called during update()."""
        signals = []
        signals.append(self._compute_vix_term_structure())
        signals.append(self._compute_yield_curve())
        signals.append(self._compute_credit_spread())
        signals.append(self._compute_hindenburg_omen())
        signals.append(self._compute_market_breadth())
        # Overall must come last — it reads the other signals
        filtered = [s for s in signals if s is not None]
        overall = self._compute_overall_regime(filtered)
        if overall is not None:
            filtered.append(overall)
        return filtered

    def _compute_vix_term_structure(self) -> Optional[MacroRegimeSignal]:
        """
        VIX / VIX3M ratio.
        < 0.9: Contango (normal, calm) -> RISK_ON
        0.9-1.0: Flat (caution) -> NEUTRAL
        > 1.0: Backwardation (panic, short-term fear > long-term) -> RISK_OFF
        > 1.15: Severe backwardation -> WARNING
        """
        # VIX comes from main macro nodes, VIX3M from regime data
        vix_node = self.node_states.get('VIX')
        vix3m_data = self._regime_data.get('VIX3M')
        if not vix3m_data:
            return None

        vix = vix_node.price if vix_node else 0
        vix3m = vix3m_data.get('current', 0)
        if vix3m == 0:
            return None

        ratio = vix / vix3m

        if ratio > 1.15:
            signal, severity = 'WARNING', 9
            desc = f'Severe VIX backwardation ({ratio:.2f}) — extreme short-term fear'
        elif ratio > 1.0:
            signal, severity = 'RISK_OFF', 6
            desc = f'VIX backwardation ({ratio:.2f}) — short-term fear exceeds long-term'
        elif ratio > 0.9:
            signal, severity = 'NEUTRAL', 3
            desc = f'VIX term structure flat ({ratio:.2f}) — caution warranted'
        else:
            signal, severity = 'RISK_ON', 1
            desc = f'VIX contango ({ratio:.2f}) — normal calm market structure'

        return MacroRegimeSignal(
            name='VIX Term Structure',
            value=round(ratio, 3),
            signal=signal,
            description=desc,
            severity=severity,
            details={'vix': round(vix, 2), 'vix3m': round(vix3m, 2), 'ratio': round(ratio, 3)},
        )

    def _compute_yield_curve(self) -> Optional[MacroRegimeSignal]:
        """
        10Y - 3M Treasury spread.
        > 1.0%: Normal (economy healthy) -> RISK_ON
        0-1.0%: Flattening -> NEUTRAL
        < 0%: Inverted (recession signal) -> RISK_OFF
        < -0.5%: Deeply inverted -> WARNING
        """
        # TNX comes from main macro nodes, IRX from regime data
        tnx_node = self.node_states.get('TREASURY_10Y')
        irx = self._regime_data.get('TREASURY_3M')
        if not irx:
            return None

        ten_y = tnx_node.price if tnx_node else 0
        three_m = irx.get('current', 0)
        spread = ten_y - three_m

        if spread < -0.5:
            signal, severity = 'WARNING', 9
            desc = f'Deeply inverted yield curve ({spread:+.2f}%) — strong recession signal'
        elif spread < 0:
            signal, severity = 'RISK_OFF', 7
            desc = f'Inverted yield curve ({spread:+.2f}%) — recession warning'
        elif spread < 1.0:
            signal, severity = 'NEUTRAL', 4
            desc = f'Flattening yield curve ({spread:+.2f}%) — slowing growth signal'
        else:
            signal, severity = 'RISK_ON', 1
            desc = f'Normal yield curve ({spread:+.2f}%) — healthy economic outlook'

        return MacroRegimeSignal(
            name='Yield Curve',
            value=round(spread, 3),
            signal=signal,
            description=desc,
            severity=severity,
            details={'10y_yield': round(ten_y, 3), '3m_yield': round(three_m, 3),
                     'spread': round(spread, 3)},
        )

    def _compute_credit_spread(self) -> Optional[MacroRegimeSignal]:
        """
        HYG/LQD ratio (high yield vs investment grade).
        Track 20-day change in ratio:
        Rising: Credit improving -> RISK_ON
        Flat: Stable -> NEUTRAL
        Falling: Credit stress -> RISK_OFF
        Falling fast (>2%): Credit crisis -> WARNING
        """
        hyg = self._regime_data.get('HIGH_YIELD')
        lqd = self._regime_data.get('INV_GRADE')
        if not hyg or not lqd:
            return None

        hyg_series = hyg.get('series')
        lqd_series = lqd.get('series')
        if hyg_series is None or lqd_series is None:
            return None
        if len(hyg_series) < 2 or len(lqd_series) < 2:
            return None

        # Align and compute ratio
        try:
            hyg_vals = hyg_series.values
            lqd_vals = lqd_series.values
            min_len = min(len(hyg_vals), len(lqd_vals))
            hyg_vals = hyg_vals[-min_len:]
            lqd_vals = lqd_vals[-min_len:]

            # Current ratio
            current_ratio = float(hyg_vals[-1]) / float(lqd_vals[-1])

            # 20-day-ago ratio (or earliest available)
            lookback = min(20, min_len - 1)
            past_ratio = float(hyg_vals[-(lookback + 1)]) / float(lqd_vals[-(lookback + 1)])

            change_pct = (current_ratio / past_ratio - 1) * 100
        except (ZeroDivisionError, IndexError):
            return None

        if change_pct < -2.0:
            signal, severity = 'WARNING', 9
            desc = f'Credit spread blowout — HYG/LQD ratio down {change_pct:.1f}% in 20d'
        elif change_pct < -0.5:
            signal, severity = 'RISK_OFF', 6
            desc = f'Credit stress — HYG/LQD ratio falling ({change_pct:+.1f}% in 20d)'
        elif change_pct < 0.5:
            signal, severity = 'NEUTRAL', 3
            desc = f'Credit stable — HYG/LQD ratio flat ({change_pct:+.1f}% in 20d)'
        else:
            signal, severity = 'RISK_ON', 1
            desc = f'Credit improving — HYG/LQD ratio rising ({change_pct:+.1f}% in 20d)'

        return MacroRegimeSignal(
            name='Credit Spread',
            value=round(change_pct, 2),
            signal=signal,
            description=desc,
            severity=severity,
            details={'hyg_lqd_ratio': round(current_ratio, 4),
                     'change_20d_pct': round(change_pct, 2)},
        )

    def _compute_hindenburg_omen(self) -> Optional[MacroRegimeSignal]:
        """
        Hindenburg Omen: simultaneously high new 52-week highs AND lows.
        Simplified version using sector ETFs.
        Count sectors within 2% of 52-week high AND sectors within 2% of 52-week low.
        If both counts >= 2: WARNING (breadth divergence).
        """
        if self._sector_daily_data is None or self._sector_daily_data.empty:
            return None

        sector_list = list(SECTOR_ETFS.keys())
        near_high = 0
        near_low = 0

        for ticker in sector_list:
            try:
                close = self._sector_daily_data['Close'][ticker].dropna()
                if len(close) < 50:
                    continue

                current = float(close.iloc[-1])
                high_52w = float(close.max())
                low_52w = float(close.min())

                if high_52w == 0:
                    continue

                pct_from_high = (high_52w - current) / high_52w
                pct_from_low = (current - low_52w) / low_52w if low_52w > 0 else 999

                if pct_from_high <= 0.02:  # within 2% of 52-week high
                    near_high += 1
                if pct_from_low <= 0.02:   # within 2% of 52-week low
                    near_low += 1
            except Exception:
                continue

        total_sectors = len(sector_list)
        triggered = near_high >= 2 and near_low >= 2

        if triggered:
            signal, severity = 'WARNING', 8
            desc = (f'Hindenburg Omen triggered — {near_high} sectors near 52w high, '
                    f'{near_low} near 52w low (breadth divergence)')
        elif near_high >= 2 and near_low >= 1:
            signal, severity = 'RISK_OFF', 5
            desc = (f'Partial breadth divergence — {near_high} near highs, '
                    f'{near_low} near lows')
        else:
            signal, severity = 'RISK_ON', 1
            desc = (f'No Hindenburg signal — {near_high} near highs, '
                    f'{near_low} near lows')

        return MacroRegimeSignal(
            name='Hindenburg Omen',
            value=1.0 if triggered else 0.0,
            signal=signal,
            description=desc,
            severity=severity,
            details={'near_52w_high': near_high, 'near_52w_low': near_low,
                     'total_sectors': total_sectors, 'triggered': triggered},
        )

    def _compute_market_breadth(self) -> Optional[MacroRegimeSignal]:
        """
        Market breadth: what % of sector ETFs are above their 50-day SMA.
        > 70%: Strong breadth -> RISK_ON
        50-70%: Mixed -> NEUTRAL
        30-50%: Weak -> RISK_OFF
        < 30%: Very weak -> WARNING
        """
        if self._sector_daily_data is None or self._sector_daily_data.empty:
            return None

        sector_list = list(SECTOR_ETFS.keys())
        above_sma = 0
        counted = 0

        for ticker in sector_list:
            try:
                close = self._sector_daily_data['Close'][ticker].dropna()
                if len(close) < 50:
                    continue

                current = float(close.iloc[-1])
                sma_50 = float(close.iloc[-50:].mean())
                counted += 1
                if current > sma_50:
                    above_sma += 1
            except Exception:
                continue

        if counted == 0:
            return None

        breadth_pct = (above_sma / counted) * 100

        if breadth_pct < 30:
            signal, severity = 'WARNING', 8
            desc = f'Very weak breadth — only {above_sma}/{counted} sectors above 50d SMA'
        elif breadth_pct < 50:
            signal, severity = 'RISK_OFF', 6
            desc = f'Weak breadth — {above_sma}/{counted} sectors above 50d SMA'
        elif breadth_pct < 70:
            signal, severity = 'NEUTRAL', 3
            desc = f'Mixed breadth — {above_sma}/{counted} sectors above 50d SMA'
        else:
            signal, severity = 'RISK_ON', 1
            desc = f'Strong breadth — {above_sma}/{counted} sectors above 50d SMA'

        return MacroRegimeSignal(
            name='Market Breadth',
            value=round(breadth_pct, 1),
            signal=signal,
            description=desc,
            severity=severity,
            details={'above_50d_sma': above_sma, 'total_sectors': counted,
                     'breadth_pct': round(breadth_pct, 1)},
        )

    def _compute_overall_regime(self, signals: List[MacroRegimeSignal]) -> Optional[MacroRegimeSignal]:
        """
        Aggregate all regime signals into one overall regime.
        Count RISK_ON vs RISK_OFF vs WARNING signals and determine overall stance.
        """
        if not signals:
            return None

        risk_on = sum(1 for s in signals if s.signal == 'RISK_ON')
        risk_off = sum(1 for s in signals if s.signal == 'RISK_OFF')
        warning = sum(1 for s in signals if s.signal == 'WARNING')
        neutral = sum(1 for s in signals if s.signal == 'NEUTRAL')
        total = len(signals)

        # Weighted score: WARNING counts double for risk-off
        risk_score = (risk_on * 1 - risk_off * 1 - warning * 2 + neutral * 0) / max(total, 1)

        if warning >= 2:
            signal, severity = 'WARNING', 9
            desc = f'Multiple warning signals ({warning} warnings) — high macro risk'
        elif risk_score > 0.3:
            signal, severity = 'RISK_ON', 2
            desc = f'Overall risk-on regime ({risk_on} bullish, {risk_off} bearish signals)'
        elif risk_score < -0.3:
            signal, severity = 'RISK_OFF', 7
            desc = f'Overall risk-off regime ({risk_off} bearish, {risk_on} bullish signals)'
        else:
            signal, severity = 'NEUTRAL', 4
            desc = f'Mixed regime — no clear direction ({risk_on} on, {risk_off} off, {neutral} neutral)'

        return MacroRegimeSignal(
            name='Overall Regime',
            value=round(risk_score, 2),
            signal=signal,
            description=desc,
            severity=severity,
            details={'risk_on': risk_on, 'risk_off': risk_off, 'warning': warning,
                     'neutral': neutral, 'risk_score': round(risk_score, 2)},
        )

    def get_regime_signals(self) -> List[Dict]:
        """Return regime signals as list of dicts, suitable for API response."""
        return [asdict(s) for s in self.regime_signals]

    def to_dict(self) -> Dict:
        """Serialize full state for API."""
        return {
            'nodes': {k: asdict(v) for k, v in self.node_states.items()},
            'cascades': [asdict(c) for c in self.cascade_alerts[:15]],
            'signals': [asdict(s) for s in self.predictive_signals],
            'sectors': self.sector_data,
            'commodities': self.commodity_data,
            'futures': self.futures_data,
            'news': self.news_events[:20],
            'regime_signals': [asdict(s) for s in self.regime_signals],
            'last_updated': time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
