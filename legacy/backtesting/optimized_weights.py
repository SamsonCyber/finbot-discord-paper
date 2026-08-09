"""
Optimized Weights — Auto-load research-validated signal weights.

Loads the best weights from completed research runs.
Falls back to cross-symbol consensus if no per-symbol data exists.
Falls back to defaults if no research has been run.

Usage:
    from src.backtesting.optimized_weights import get_weights
    weights = get_weights("AAPL")  # returns per-symbol optimized weights
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional


RESEARCH_DIR = Path("data/research")
PROFILES_DIR = Path("data/profiles")

# Cross-symbol consensus weights — updated 2026-03-24
# Validated on 90 days of 1-min bars (Dec 2025 – Mar 2026).
# Mean reversion dominates at minute resolution across ALL symbols,
# including ETFs (SPY/QQQ) where it was anti-predictive at hourly.
# Momentum contributes weak edge. Flow signals are noise from bars.
#
# Backtest results (threshold 8.0, balanced bull/bear):
#   AAPL 56.7%, GOOGL 55.1%, AMZN 55.0%, META 53.8%, MSFT 53.9%
#   TSLA 52.0%, QQQ 51.6%, NVDA 51.9%, SPY 51.2%
CONSENSUS_WEIGHTS = {
    'mean_reversion': 0.70,
    'momentum': 0.10,
    'vwap': 0.15,
    'relative_volume': 0.05,
    'order_flow': 0.0,       # noise from bar-level synthetic buy/sell
    'book_imbalance': 0.0,   # needs L2 data
    'microprice': 0.0,       # needs L2 data
    'vpin': 0.0,             # noise from bar-level synthetic buy/sell
    'gex': 0.0,              # no options data in bars
    'kyle_lambda': 0.0,
    'iv_analysis': 0.0,
    'put_call_ratio': 0.0,
    'dark_pool': 0.0,
}

# Hourly consensus (kept for hourly-mode callers)
HOURLY_CONSENSUS_WEIGHTS = {
    'mean_reversion': 0.45,
    'momentum': 0.25,
    'vwap': 0.20,
    'relative_volume': 0.10,
    'order_flow': 0.0,
    'book_imbalance': 0.0,
    'microprice': 0.0,
    'vpin': 0.0,
    'gex': 0.0,
    'kyle_lambda': 0.0,
    'iv_analysis': 0.0,
    'put_call_ratio': 0.0,
    'dark_pool': 0.0,
}

# Per-symbol strategy profiles from hypothesis engine + deep research
# strategy: 'composite' (weighted blend), 'mr_only' (mean reversion dominant),
#           'ofi_heavy' (order flow dominant)
# Validated: hypothesis_engine run_all on 2-year hourly data (2024-06 to 2026-03)
PER_SYMBOL = {
    'AAPL': {
        'strategy': 'mr_only',   # hypothesis B0: MR-only +9.5pp HR (p=0.01)
        'horizon': 50,
        'weights': {
            'mean_reversion': 0.85, 'vwap': 0.10, 'momentum': 0.05,
            'order_flow': 0.0, 'book_imbalance': 0.0, 'microprice': 0.0,
            'vpin': 0.0, 'relative_volume': 0.0,
            'gex': 0.0, 'kyle_lambda': 0.0,
            'iv_analysis': 0.0, 'put_call_ratio': 0.0, 'dark_pool': 0.0,
        },
        # Bar-mode validated: 57.7% at 5-bar (threshold 8.0, 1514 predictions)
        'filters': {
            'require_agreement': True,      # G0/G1: +5.3pp when VWAP+MR agree
        },
    },
    # SPY: at hourly, momentum-only was best (MR IC = -0.1373).
    # At 1-min bars, MR works (51.2% at consensus). Use consensus weights.
    # Keeping entry for documentation — no override needed.
    # NVDA: at hourly, momentum-only (MR IC = -0.0667).
    # At 1-min bars, MR works (51.9% at consensus). Use consensus weights.
    # QQQ: same — hourly momentum-only, but MR works at 1-min (51.6%).
    # Both fall through to consensus weights now.
}


def get_strategy(symbol: str = "") -> str:
    """Get the optimal strategy type for a symbol."""
    symbol = symbol.upper()
    if symbol in PER_SYMBOL:
        return PER_SYMBOL[symbol].get('strategy', 'composite')
    return 'composite'


def get_filters(symbol: str = "") -> Dict:
    """Get signal filters for a symbol (from hypothesis engine)."""
    symbol = symbol.upper()
    if symbol in PER_SYMBOL:
        return PER_SYMBOL[symbol].get('filters', {})
    return {}


def _normalize_keys(weights: Dict[str, float]) -> Dict[str, float]:
    """Normalize display names to internal keys.

    Research files and community ensemble use display names like
    'Mean Reversion', but SignalScorer expects 'mean_reversion'.
    """
    KEY_MAP = {
        'Mean Reversion': 'mean_reversion',
        'Order Flow': 'order_flow',
        'Book Imbalance': 'book_imbalance',
        'Rel Volume': 'relative_volume',
        'Kyle\'s λ': 'kyle_lambda',
        'Kyles Lambda': 'kyle_lambda',
        'Microprice': 'microprice',
        'Momentum': 'momentum',
        'VPIN': 'vpin',
        'VWAP': 'vwap',
        'IV Regime': 'iv_analysis',
        'GEX Regime': 'gex',
        'Put/Call': 'put_call_ratio',
        'Dark Pool': 'dark_pool',
        'Social Volume': 'social_volume',
    }
    normalized = {}
    for k, v in weights.items():
        internal = KEY_MAP.get(k, k.lower().replace(' ', '_'))
        normalized[internal] = v
    return normalized


def get_weights(symbol: str = "", user_id: int = None) -> Dict[str, float]:
    """
    Get the best available weights for a symbol.

    Priority:
    1. Per-user per-ticker profile (data/profiles/user_{id}/{SYMBOL}.json)
    2. Per-ticker calibration cache (data/calibration/{SYMBOL}.json)
    3. Per-symbol weights from latest research run (data/research/)
    4. Hardcoded per-symbol weights from deep research
    5. Cross-symbol consensus weights
    """
    symbol = symbol.upper()

    # Per-user profile takes top priority
    if user_id is not None:
        user_weights = load_user_weights(user_id, symbol)
        if user_weights:
            return _normalize_keys(user_weights)

    # Community ensemble (blended from all users' optimized weights)
    try:
        from src.community import get_ensemble_weights
        ensemble = get_ensemble_weights(symbol)
        if ensemble:
            return _normalize_keys(ensemble)
    except Exception:
        pass

    # Try calibration cache — only use if IC was positive (otherwise
    # the rolling window hit a bad regime and we're better off with
    # the longer-horizon research weights)
    try:
        from .calibration import load_calibration
        cal = load_calibration(symbol)
        if cal and cal.status == "calibrated" and cal.composite_ic > 0 and cal.weights:
            # Check weights aren't uniform (uniform = nothing worked)
            vals = list(cal.weights.values())
            if len(set(round(v, 4) for v in vals)) > 1:
                return _normalize_keys(cal.weights)
    except Exception:
        pass

    # Try loading from latest research file
    dynamic = _load_latest_research_weights(symbol)
    if dynamic:
        return _normalize_keys(dynamic)

    # Hardcoded per-symbol (already uses internal keys)
    if symbol in PER_SYMBOL:
        return PER_SYMBOL[symbol]['weights']

    # Cross-symbol consensus
    return dict(CONSENSUS_WEIGHTS)


def get_horizon(symbol: str = "") -> int:
    """Get the optimal prediction horizon for a symbol."""
    symbol = symbol.upper()
    if symbol in PER_SYMBOL:
        return PER_SYMBOL[symbol]['horizon']
    return 20  # default


def _load_latest_research_weights(symbol: str) -> Optional[Dict[str, float]]:
    """Try to load weights from the most recent research run for this symbol.

    Skips research files that have non-zero microprice weight — those were
    generated before flow-signal gating was added and their weights are
    contaminated by anti-predictive signals (microprice IC = -0.10 to -0.22
    with synthetic book data).
    """
    if not RESEARCH_DIR.exists():
        return None

    files = sorted(RESEARCH_DIR.glob(f"research_{symbol}_*.json"), reverse=True)
    for f in files:
        try:
            data = json.loads(f.read_text())
            weights = data.get('best_weights', {})
            if not weights:
                continue
            # Skip stale research with non-zero microprice (pre-flow-gating)
            normalized = _normalize_keys(weights)
            if normalized.get('microprice', 0) > 0.001:
                continue
            return weights
        except Exception:
            continue

    return None


# ─── Per-User Profile Storage ────────────────────────────────────────

def _user_dir(user_id: int) -> Path:
    d = PROFILES_DIR / f"user_{user_id}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_user_weights(user_id: int, symbol: str, weights: Dict[str, float],
                      metadata: Dict = None):
    """Save optimized weights to a user's profile for a ticker."""
    from src.input_guard import safe_ticker
    symbol = safe_ticker(symbol)
    profile = {
        "symbol": symbol,
        "weights": weights,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if metadata:
        profile.update(metadata)
    path = _user_dir(user_id) / f"{symbol}.json"
    path.write_text(json.dumps(profile, indent=2))


def load_user_weights(user_id: int, symbol: str) -> Optional[Dict[str, float]]:
    """Load a user's saved weights for a ticker. Returns None if not profiled."""
    from src.input_guard import safe_ticker
    symbol = safe_ticker(symbol)
    path = PROFILES_DIR / f"user_{user_id}" / f"{symbol}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        return data.get("weights")
    except Exception:
        return None


def load_user_profile(user_id: int, symbol: str) -> Optional[Dict]:
    """Load the full profile (weights + metadata) for a user's ticker."""
    from src.input_guard import safe_ticker
    symbol = safe_ticker(symbol)
    path = PROFILES_DIR / f"user_{user_id}" / f"{symbol}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def get_user_tickers(user_id: int) -> List[Dict]:
    """List all tickers a user has profiled, with summary metadata."""
    d = PROFILES_DIR / f"user_{user_id}"
    if not d.exists():
        return []
    results = []
    for f in sorted(d.glob("*.json")):
        try:
            data = json.loads(f.read_text())
            results.append({
                "symbol": data.get("symbol", f.stem),
                "saved_at": data.get("saved_at", ""),
                "source": data.get("source", "manual"),
                "sharpe": data.get("sharpe"),
                "hit_rate": data.get("hit_rate"),
            })
        except Exception:
            continue
    return results


def delete_user_weights(user_id: int, symbol: str) -> bool:
    """Delete a user's profile for a ticker. Returns True if deleted."""
    from src.input_guard import safe_ticker
    symbol = safe_ticker(symbol)
    path = PROFILES_DIR / f"user_{user_id}" / f"{symbol}.json"
    if path.exists():
        path.unlink()
        return True
    return False
