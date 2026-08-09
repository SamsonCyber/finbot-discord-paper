"""
Knowledge Graph Hypothesis Engine — Tests graph topology modifications.

The MarketGraph in knowledge_graph.py has hardcoded edge weights, decay
per hop, and lag ticks. This engine tests whether different graph
topologies improve cascade prediction accuracy.

Tunable parameters:
- DECAY_PER_HOP (currently 0.65 — 35% decay per hop)
- MAX_DEPTH (currently 3)
- Individual edge weights between sectors/assets/macro
- Lag ticks on specific edges

Eval metric: Cascade prediction accuracy — when a shock hits one node,
does the predicted cascade match what actually happened in historical data?

Two eval modes:
1. Empirical (primary): Uses resolved cascade_predictions from the DB.
   For each historical cascade, re-simulates with candidate params and
   scores predicted vs actual direction, magnitude, and timing.
2. Proxy (fallback): Uses yfinance cross-asset lead-lag correlations
   when <50 resolved cascade predictions exist.
"""

import json
import sqlite3
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Any, Optional
from copy import deepcopy

from .layer_registry import LayerResult, LayerName


DEFAULT_GRAPH_PARAMS = {
    "decay_per_hop": 0.65,
    "max_depth": 3,
    # Key edge weights (source -> target -> weight)
    "edge_overrides": {},
    # Lag tick overrides
    "lag_overrides": {},
}


@dataclass
class GraphHypothesis:
    """A single graph topology modification to test."""
    id: str
    name: str
    description: str
    param_changes: Dict[str, Any]


def generate_graph_hypotheses() -> List[GraphHypothesis]:
    """Generate knowledge graph hypotheses to test."""
    hypotheses = []
    idx = 0

    # ── Decay per hop ─────────────────────────────────────────
    for decay in [0.40, 0.50, 0.55, 0.75, 0.80, 0.90]:
        hypotheses.append(GraphHypothesis(
            id=f"GRP{idx}", name=f"Decay={decay}",
            description=f"Change cascade decay from 0.65 to {decay} per hop",
            param_changes={"decay_per_hop": decay},
        ))
        idx += 1

    # ── Max depth ─────────────────────────────────────────────
    for depth in [1, 2, 4, 5]:
        hypotheses.append(GraphHypothesis(
            id=f"GRP{idx}", name=f"Max depth={depth}",
            description=f"Change cascade depth from 3 to {depth}",
            param_changes={"max_depth": depth},
        ))
        idx += 1

    # ── Key edge weight modifications ─────────────────────────
    # These are the most impactful edges in the graph
    key_edges = [
        ("fed_rates", "XLK", "Fed→Tech"),
        ("fed_rates", "XLRE", "Fed→Real Estate"),
        ("fed_rates", "XLF", "Fed→Financials"),
        ("XLK", "SPY", "Tech→SPY"),
        ("vix_term", "SPY", "VIX→SPY"),
    ]

    for source, target, label in key_edges:
        for weight_delta in [-0.3, -0.15, 0.15, 0.3]:
            hypotheses.append(GraphHypothesis(
                id=f"GRP{idx}", name=f"{label} w+={weight_delta:+.2f}",
                description=f"Shift {source}→{target} weight by {weight_delta}",
                param_changes={"edge_overrides": {f"{source}->{target}": weight_delta}},
            ))
            idx += 1

    # ── Lag modifications on key edges ────────────────────────
    for source, target, label in key_edges[:3]:
        for lag in [1, 3, 5, 10]:
            hypotheses.append(GraphHypothesis(
                id=f"GRP{idx}", name=f"{label} lag={lag}",
                description=f"Change {source}→{target} lag to {lag} ticks",
                param_changes={"lag_overrides": {f"{source}->{target}": lag}},
            ))
            idx += 1

    # ── Combined: faster propagation ──────────────────────────
    hypotheses.append(GraphHypothesis(
        id=f"GRP{idx}", name="Fast cascade",
        description="Higher decay (0.80) + deeper (depth 4) — shocks travel further",
        param_changes={"decay_per_hop": 0.80, "max_depth": 4},
    ))
    idx += 1

    # ── Combined: shallow/strong propagation ──────────────────
    hypotheses.append(GraphHypothesis(
        id=f"GRP{idx}", name="Shallow cascade",
        description="Lower decay (0.50) + shallow (depth 2) — only direct neighbors matter",
        param_changes={"decay_per_hop": 0.50, "max_depth": 2},
    ))
    idx += 1

    return hypotheses


CASCADE_DB_MIN_ROWS = 50  # Minimum resolved predictions to use empirical eval
CASCADE_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "passive" / "tracker.db"


def _load_cascade_outcomes(db_path: Path = CASCADE_DB_PATH) -> List[Dict]:
    """Load resolved cascade predictions from the passive tracker DB."""
    if not db_path.exists():
        return []
    try:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT source_node, target_node, edge_weight, shock, "
            "predicted_impact, predicted_direction, lag_ticks, path, "
            "actual_change_pct, actual_direction, direction_correct, "
            "magnitude_error, peak_horizon, timing_correct, "
            "change_1m, change_5m, change_15m, change_60m "
            "FROM cascade_predictions WHERE resolved = 1"
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        return []


def _build_graph_with_params(params: Dict):
    """Build a MarketGraph with overridden params."""
    from src.agents.knowledge_graph import MarketGraph
    graph = MarketGraph()
    graph.DECAY_PER_HOP = params.get("decay_per_hop", 0.65)
    graph.MAX_DEPTH = params.get("max_depth", 3)
    graph.build_default_graph()

    # Apply edge weight overrides
    for key, delta in params.get("edge_overrides", {}).items():
        parts = key.split("->")
        if len(parts) != 2:
            continue
        src, tgt = parts
        # Find and adjust the edge weight
        for edge in graph._adjacency.get(src, []):
            if edge.target == tgt:
                edge.weight = max(-1.0, min(1.0, edge.weight + delta))
                break

    # Apply lag overrides
    for key, new_lag in params.get("lag_overrides", {}).items():
        parts = key.split("->")
        if len(parts) != 2:
            continue
        src, tgt = parts
        for edge in graph._adjacency.get(src, []):
            if edge.target == tgt:
                edge.lag_ticks = new_lag
                break

    return graph


def eval_from_cascade_db(params: Dict, outcomes: List[Dict]) -> float:
    """Score a graph config against real cascade outcomes.

    For each resolved prediction, re-simulate the cascade with the candidate
    params and score:
      - Direction accuracy (40% weight): did the re-simulated prediction
        match the actual direction of the target?
      - Magnitude accuracy (30% weight): how close was the predicted impact
        to the actual change?
      - Timing accuracy (30% weight): did the peak price move arrive at the
        horizon closest to the predicted lag?

    Returns a composite score 0-1.
    """
    graph = _build_graph_with_params(params)

    dir_scores = []
    mag_scores = []
    timing_scores = []

    for row in outcomes:
        source = row["source_node"]
        target = row["target_node"]
        shock = row["shock"]
        actual_change = row["actual_change_pct"]
        actual_dir = row["actual_direction"]

        if actual_change is None or source not in graph.nodes:
            continue

        # Re-simulate cascade with candidate params
        effects = graph.get_cascade_effects(source, shock)
        # Find the effect on our target node
        target_effect = None
        for eff in effects:
            if eff.target == target:
                target_effect = eff
                break

        if target_effect is None:
            # This config doesn't even predict an effect on this target
            dir_scores.append(0.0)
            mag_scores.append(0.0)
            timing_scores.append(0.0)
            continue

        # Direction score
        pred_dir = "BULLISH" if target_effect.impact > 0 else "BEARISH"
        dir_correct = 1.0 if pred_dir == actual_dir else 0.0
        dir_scores.append(dir_correct)

        # Magnitude score: 1 / (1 + |predicted - actual|), normalized
        mag_err = abs(target_effect.impact - (actual_change or 0))
        mag_score = 1.0 / (1.0 + mag_err * 100)  # Scale error since changes are small %
        mag_scores.append(mag_score)

        # Timing score: check if the re-predicted lag matches the horizon
        # where the actual peak move occurred
        peak_h = row.get("peak_horizon")  # e.g. "5m"
        if peak_h:
            try:
                peak_min = int(peak_h.replace("m", ""))
                lag_match = 1.0 / (1.0 + abs(target_effect.delay - peak_min))
                timing_scores.append(lag_match)
            except (ValueError, TypeError):
                timing_scores.append(0.5)
        else:
            timing_scores.append(0.5)

    if not dir_scores:
        return 0.0

    avg_dir = np.mean(dir_scores)
    avg_mag = np.mean(mag_scores)
    avg_timing = np.mean(timing_scores)

    # Weighted composite: direction matters most, but magnitude and timing
    # are what make edges actually useful for trading
    return 0.4 * avg_dir + 0.3 * avg_mag + 0.3 * avg_timing


def _eval_proxy(params: Dict, returns: Dict) -> float:
    """Fallback: score graph config by cross-asset lead-lag correlation."""
    decay = params.get("decay_per_hop", 0.65)

    total_score = 0.0
    n_pairs = 0

    pairs = [
        ("XLK", "SPY", 1),    # Tech leads SPY by ~1 day
        ("XLK", "QQQ", 0),    # Tech ≈ QQQ same day
        ("XLF", "SPY", 1),    # Financials lead SPY
        ("XLE", "SPY", 2),    # Energy leads SPY with more lag
    ]

    for leader, follower, expected_lag in pairs:
        if leader not in returns or follower not in returns:
            continue

        lead_rets = returns[leader]
        follow_rets = returns[follower]

        common = lead_rets.index.intersection(follow_rets.index)
        if len(common) < 50:
            continue

        lead = lead_rets.loc[common].values
        follow = follow_rets.loc[common].values

        best_corr = 0.0
        best_lag = 0
        for lag in range(6):
            if lag >= len(lead) - 10:
                break
            if lag == 0:
                c = np.corrcoef(lead[:-1] if len(lead) > len(follow) else lead,
                                 follow[:len(lead)])[0, 1]
            else:
                n = min(len(lead) - lag, len(follow))
                c = np.corrcoef(lead[:n], follow[lag:lag+n])[0, 1]

            if not np.isnan(c) and abs(c) > abs(best_corr):
                best_corr = c
                best_lag = lag

        lag_match = 1.0 / (1.0 + abs(best_lag - expected_lag))
        predicted_impact = decay ** (expected_lag if expected_lag > 0 else 1)
        pair_score = abs(best_corr) * lag_match * predicted_impact
        total_score += pair_score
        n_pairs += 1

    return total_score / max(n_pairs, 1)


def run_graph_hypotheses(
    symbols: List[str],
    start: str = "2025-06-01",
    end: str = "2026-03-20",
    resolution: str = "1d",
    current_params: Optional[Dict] = None,
) -> LayerResult:
    """
    Test graph hypotheses by measuring cascade prediction accuracy.

    Two modes:
    1. Empirical (primary): When ≥50 resolved cascade predictions exist in the
       DB, each hypothesis is scored by re-simulating cascades and comparing
       to actual outcomes (direction + magnitude + timing).
    2. Proxy (fallback): Uses yfinance cross-asset lead-lag correlation when
       insufficient cascade data exists.
    """
    if current_params is None:
        current_params = deepcopy(DEFAULT_GRAPH_PARAMS)

    hypotheses = generate_graph_hypotheses()
    print(f"  [GraphLayer] Testing {len(hypotheses)} hypotheses")

    # Try empirical eval first
    outcomes = _load_cascade_outcomes()
    use_empirical = len(outcomes) >= CASCADE_DB_MIN_ROWS

    if use_empirical:
        print(f"  [GraphLayer] Using EMPIRICAL eval ({len(outcomes)} resolved cascades)")
        eval_fn = lambda params: eval_from_cascade_db(params, outcomes)
    else:
        print(f"  [GraphLayer] Using PROXY eval ({len(outcomes)} cascades < {CASCADE_DB_MIN_ROWS} threshold)")
        # Load cross-asset daily returns for proxy
        try:
            import yfinance as yf
            tickers = "SPY QQQ XLK XLF XLE XLV XLRE"
            data = yf.download(tickers, start=start, end=end,
                              interval="1d", progress=False, threads=True)
            if data.empty:
                return LayerResult(layer=LayerName.KNOWLEDGE_GRAPH.value,
                                  error="No cross-asset data")

            returns = {}
            for ticker in tickers.split():
                try:
                    close = data['Close'][ticker].dropna()
                    rets = close.pct_change().dropna()
                    returns[ticker] = rets
                except (KeyError, TypeError):
                    continue

            if len(returns) < 3:
                return LayerResult(layer=LayerName.KNOWLEDGE_GRAPH.value,
                                  error="Insufficient cross-asset data")
        except Exception as e:
            return LayerResult(layer=LayerName.KNOWLEDGE_GRAPH.value,
                              error=f"Data load failed: {e}")

        eval_fn = lambda params: _eval_proxy(params, returns)

    baseline_score = eval_fn(current_params)
    print(f"    Baseline cascade score: {baseline_score:.4f}")

    accepted = []
    best_delta = 0.0
    best_params = current_params

    for hyp in hypotheses:
        merged = deepcopy(current_params)
        merged.update(hyp.param_changes)

        try:
            score = eval_fn(merged)
            delta = score - baseline_score

            if delta > 0.001:
                accepted.append({
                    "id": hyp.id,
                    "name": hyp.name,
                    "delta_score": float(delta),
                    "param_changes": hyp.param_changes,
                })
                print(f"    ACCEPT: {hyp.name} d={delta:+.4f}")

                if delta > best_delta:
                    best_delta = delta
                    best_params = merged
        except (ValueError, KeyError, IndexError) as e:
            print(f"    {hyp.name} error: {e}")
            continue

    print(f"  [GraphLayer] Accepted {len(accepted)}/{len(hypotheses)}")

    return LayerResult(
        layer=LayerName.KNOWLEDGE_GRAPH.value,
        hypotheses_tested=len(hypotheses),
        hypotheses_accepted=len(accepted),
        best_config=best_params,
        baseline_metric=float(baseline_score),
        improved_metric=float(baseline_score + best_delta),
        delta=float(best_delta),
        details={
            "accepted": accepted,
            "eval_mode": "empirical" if use_empirical else "proxy",
            "cascade_outcomes_count": len(outcomes),
        },
        converged=len(accepted) == 0,
    )
