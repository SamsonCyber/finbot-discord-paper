"""
Hypothesis Policy — Learned generation strategy for the hypothesis factory.

Sits between raw generators and budget allocation. After each research run,
ingests results and updates a policy state file. Before each generation round,
the factory reads the policy and adjusts budget split, parameter priors,
signal pair weights, and blacklists.

This is recursive optimization: the outer loop (policy learner) optimizes
the inner loop's (hypothesis factory) search strategy.
"""

import json
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

DATA_DIR = Path(__file__).parent.parent / "data"
REPORT_DIR = DATA_DIR / "research"
POLICY_PATH = DATA_DIR / "hypothesis_policy.json"

# EMA smoothing factor: 30% weight to newest run, 70% to history
EMA_ALPHA = 0.3

# Budget split constraints
BUDGET_FLOOR_PCT = 0.15   # no bucket below 15%
BUDGET_CEIL_PCT = 0.50    # no bucket above 50%

# Blacklist thresholds
BLACKLIST_MIN_TESTS = 5
BLACKLIST_MAX_RATE = 0.0  # 0 accepts out of 5+ tests
BLACKLIST_REVIEW_INTERVAL = 10  # re-evaluate every N ingested runs

# Boost/depress thresholds for signal pairs
PAIR_BOOST_THRESHOLD = 0.40    # >40% acceptance → 2x weight
PAIR_DEPRESS_THRESHOLD = 0.10  # <10% acceptance over 5+ tests → 0.5x weight
PAIR_MIN_TESTS = 3


# ─── Category → Generator mapping ────────────────────────────────────

# Engine categories (A-G series) map to factory generator types
CATEGORY_TO_GENERATOR = {
    "signal_selection": "combo",       # dropping signals → informs combo composition
    "signal_combination": "arithmetic",  # combining signals → arithmetic ops
    "regime_filter": "parametric",     # vol/trend filters → parametric thresholds
    "resolution": "parametric",        # horizon changes → parametric horizons
    "algorithm_variant": "parametric", # z-score/decay → parametric strength
    "event_conditioning": "parametric",
    "cross_signal": "arithmetic",      # signal interactions → arithmetic pairs
}

# Factory hypothesis name patterns → generator type
FACTORY_PREFIX_MAP = {
    "factory:horizon_": "parametric",
    "factory:vol_": "parametric",
    "factory:strong_signal_": "parametric",
    "factory:ratio_": "arithmetic",
    "factory:diff_": "arithmetic",
    "factory:lag": "arithmetic",
    "factory:cond_": "arithmetic",
    "factory:agree_": "arithmetic",
    "factory:combo_": "combo",
}

# Engine hypothesis names → parameter extraction patterns
HORIZON_PATTERN = re.compile(r"(\d+)[- ]?(?:bar|tick|t)\b", re.IGNORECASE)
SIGNAL_NAME_PATTERN = re.compile(
    r"(mean.?rev|order.?flow|vwap|book.?imb|momentum|microprice|vpin|hawkes|"
    r"iv.?anal|put.?call|gex|rel.?vol)",
    re.IGNORECASE,
)


def _classify_generator(hypothesis_name: str, category: str) -> str:
    """Determine which generator type a hypothesis belongs to."""
    # Factory hypotheses have explicit prefixes
    for prefix, gen_type in FACTORY_PREFIX_MAP.items():
        if hypothesis_name.startswith(prefix):
            return gen_type
    # Engine hypotheses classified by category
    return CATEGORY_TO_GENERATOR.get(category, "unknown")


def _extract_horizon(name: str, description: str) -> Optional[int]:
    """Extract prediction horizon from hypothesis name/description."""
    for text in [name, description]:
        m = HORIZON_PATTERN.search(text)
        if m:
            return int(m.group(1))
    return None


def _extract_signal_pair(name: str, description: str) -> Optional[Tuple[str, str]]:
    """Extract signal pair from hypothesis name/description."""
    signals = []
    for text in [name, description]:
        signals.extend(SIGNAL_NAME_PATTERN.findall(text))
    # Deduplicate and normalize
    seen = set()
    unique = []
    for s in signals:
        normalized = s.lower().replace(" ", "_").replace("-", "_")
        if normalized not in seen:
            seen.add(normalized)
            unique.append(normalized)
    if len(unique) >= 2:
        pair = tuple(sorted(unique[:2]))
        return pair
    return None


# ─── Policy data structures ──────────────────────────────────────────

@dataclass
class HypothesisPolicy:
    version: int = 1
    last_updated: str = ""
    runs_ingested: int = 0

    # Dynamic budget allocation (fractions summing to 1.0)
    exploit_pct: float = 0.333
    explore_pct: float = 0.333
    random_pct: float = 0.334

    # Per-generator win rates
    generator_stats: Dict[str, dict] = field(default_factory=lambda: {
        "parametric": {"tested": 0, "accepted": 0, "win_rate": 0.0},
        "arithmetic": {"tested": 0, "accepted": 0, "win_rate": 0.0},
        "combo": {"tested": 0, "accepted": 0, "win_rate": 0.0},
    })

    # Per-category win rates (engine categories A-G)
    category_stats: Dict[str, dict] = field(default_factory=dict)

    # Parameter priors (weights for sampling, will be normalized)
    horizon_weights: Dict[str, float] = field(default_factory=lambda: {
        "5": 1.0, "15": 1.0, "30": 1.0, "40": 1.0,
    })
    vol_weights: Dict[str, float] = field(default_factory=lambda: {
        "p25_below": 1.0, "p25_above": 1.0, "p75_below": 1.0, "p75_above": 1.0,
    })
    strength_weights: Dict[str, float] = field(default_factory=lambda: {
        "0.15": 1.0, "0.2": 1.0, "0.4": 1.0, "0.5": 1.0,
    })

    # Signal pair scores
    signal_pair_scores: Dict[str, dict] = field(default_factory=dict)

    # Blacklisted hypothesis name patterns
    blacklist: List[str] = field(default_factory=list)

    # Tracking for blacklist review
    ingested_since_review: int = 0

    def budget_split(self, budget: int) -> Tuple[int, int, int]:
        """Return (exploit, explore, random) counts summing to budget."""
        if budget < 3:
            return (budget, 0, 0) if budget > 0 else (0, 0, 0)
        exploit = max(1, round(self.exploit_pct * budget))
        explore = max(1, round(self.explore_pct * budget))
        rand = max(1, budget - exploit - explore)
        # If rounding pushed total over budget, trim the largest bucket
        while exploit + explore + rand > budget:
            if exploit >= explore and exploit >= rand:
                exploit -= 1
            elif explore >= rand:
                explore -= 1
            else:
                rand -= 1
        # If under budget, add to smallest
        while exploit + explore + rand < budget:
            if exploit <= explore and exploit <= rand:
                exploit += 1
            elif explore <= rand:
                explore += 1
            else:
                rand += 1
        return exploit, explore, rand

    def is_blacklisted(self, hypothesis_name: str) -> bool:
        return any(bl in hypothesis_name for bl in self.blacklist)

    def pair_weight(self, sig1: str, sig2: str) -> float:
        """Return sampling weight for a signal pair (1.0 = neutral)."""
        key = "+".join(sorted([sig1.lower(), sig2.lower()]))
        ps = self.signal_pair_scores.get(key)
        if ps is None or ps.get("tested", 0) < PAIR_MIN_TESTS:
            return 1.0
        rate = ps.get("accepted", 0) / ps["tested"]
        if rate >= PAIR_BOOST_THRESHOLD:
            return 2.0
        if rate <= PAIR_DEPRESS_THRESHOLD and ps["tested"] >= 5:
            return 0.5
        return 1.0

    def boosted_pairs(self) -> List[Tuple[str, str]]:
        """Return signal pairs with acceptance rate above boost threshold."""
        result = []
        for key, ps in self.signal_pair_scores.items():
            if ps.get("tested", 0) < PAIR_MIN_TESTS:
                continue
            rate = ps.get("accepted", 0) / ps["tested"]
            if rate >= PAIR_BOOST_THRESHOLD:
                parts = key.split("+")
                if len(parts) == 2:
                    result.append(tuple(parts))
        return result

    def horizon_prior(self) -> Dict[int, float]:
        """Return normalized horizon weights."""
        total = sum(self.horizon_weights.values())
        if total == 0:
            return {int(k): 1.0 for k in self.horizon_weights}
        return {int(k): v / total for k, v in self.horizon_weights.items()}


# ─── Load / Save ─────────────────────────────────────────────────────

def load_policy() -> HypothesisPolicy:
    """Load policy from disk, or return defaults if missing."""
    if not POLICY_PATH.exists():
        return HypothesisPolicy()
    try:
        raw = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
        p = HypothesisPolicy()
        for k in ["version", "last_updated", "runs_ingested",
                   "exploit_pct", "explore_pct", "random_pct",
                   "generator_stats", "category_stats",
                   "horizon_weights", "vol_weights", "strength_weights",
                   "signal_pair_scores", "blacklist",
                   "ingested_since_review"]:
            if k in raw:
                setattr(p, k, raw[k])
        return p
    except Exception:
        return HypothesisPolicy()


def save_policy(policy: HypothesisPolicy):
    """Write policy to disk."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    policy.last_updated = time.strftime("%Y-%m-%dT%H:%M:%S")
    out = {
        "version": policy.version,
        "last_updated": policy.last_updated,
        "runs_ingested": policy.runs_ingested,
        "exploit_pct": round(policy.exploit_pct, 3),
        "explore_pct": round(policy.explore_pct, 3),
        "random_pct": round(policy.random_pct, 3),
        "generator_stats": policy.generator_stats,
        "category_stats": policy.category_stats,
        "horizon_weights": {k: round(v, 3) for k, v in policy.horizon_weights.items()},
        "vol_weights": {k: round(v, 3) for k, v in policy.vol_weights.items()},
        "strength_weights": {k: round(v, 3) for k, v in policy.strength_weights.items()},
        "signal_pair_scores": policy.signal_pair_scores,
        "blacklist": policy.blacklist,
        "ingested_since_review": policy.ingested_since_review,
    }
    POLICY_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")


# ─── Core learning loop ─────────────────────────────────────────────

def _parse_report(report_path: str) -> Optional[dict]:
    """Read a hypothesis report JSON."""
    try:
        p = Path(report_path)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def update_policy(report_path: str) -> HypothesisPolicy:
    """
    Ingest a hypothesis report and update the generation policy.

    Called after each research run completes. Reads the report,
    classifies each result by generator type and parameter range,
    updates win rates via EMA, adjusts budget split, and manages
    the blacklist.
    """
    policy = load_policy()
    report = _parse_report(report_path)
    if report is None or "results" not in report:
        return policy

    results = report["results"]
    if not results:
        return policy

    # ── Classify and tally per-generator, per-category results ──
    gen_run = {"parametric": [0, 0], "arithmetic": [0, 0], "combo": [0, 0], "unknown": [0, 0]}
    cat_run = {}

    for r in results:
        name = r.get("hypothesis_name", r.get("hypothesis_id", ""))
        category = r.get("category", "unknown")
        accepted = r.get("accepted", False)
        delta_hr = r.get("delta_hr", 0.0) or 0.0
        delta_ic = r.get("delta_ic", 0.0) or 0.0
        description = r.get("description", "")

        # Generator classification
        gen_type = _classify_generator(name, category)
        if gen_type in gen_run:
            gen_run[gen_type][0] += 1  # tested
            if accepted:
                gen_run[gen_type][1] += 1  # accepted

        # Category stats
        if category not in cat_run:
            cat_run[category] = [0, 0]
        cat_run[category][0] += 1
        if accepted:
            cat_run[category][1] += 1

        # Parameter extraction: horizons
        horizon = _extract_horizon(name, description)
        if horizon is not None:
            h_key = str(horizon)
            if h_key in policy.horizon_weights:
                if accepted:
                    policy.horizon_weights[h_key] *= 1.15  # boost winners
                else:
                    policy.horizon_weights[h_key] *= 0.95  # slight decay

        # Parameter extraction: signal pairs
        pair = _extract_signal_pair(name, description)
        if pair is not None:
            pair_key = "+".join(sorted(pair))
            if pair_key not in policy.signal_pair_scores:
                policy.signal_pair_scores[pair_key] = {
                    "tested": 0, "accepted": 0, "avg_delta_hr": 0.0,
                }
            ps = policy.signal_pair_scores[pair_key]
            ps["tested"] += 1
            if accepted:
                ps["accepted"] += 1
            # Running average delta_hr
            n = ps["tested"]
            ps["avg_delta_hr"] += (delta_hr - ps["avg_delta_hr"]) / n

        # Strength threshold extraction (from factory names)
        if name.startswith("factory:strong_signal_"):
            try:
                thresh = name.split("_")[-1]
                if thresh in policy.strength_weights:
                    if accepted:
                        policy.strength_weights[thresh] *= 1.15
                    else:
                        policy.strength_weights[thresh] *= 0.95
            except (IndexError, ValueError):
                pass

        # Vol threshold extraction
        if name.startswith("factory:vol_"):
            for vk in policy.vol_weights:
                if vk in name:
                    if accepted:
                        policy.vol_weights[vk] *= 1.15
                    else:
                        policy.vol_weights[vk] *= 0.95

    # ── Update generator win rates via EMA ──
    for gen_type in ["parametric", "arithmetic", "combo"]:
        tested, accepted_n = gen_run[gen_type]
        if tested == 0:
            continue
        gs = policy.generator_stats.get(gen_type, {"tested": 0, "accepted": 0, "win_rate": 0.0})
        run_rate = accepted_n / tested
        if gs["tested"] == 0:
            gs["win_rate"] = run_rate
        else:
            gs["win_rate"] = EMA_ALPHA * run_rate + (1 - EMA_ALPHA) * gs["win_rate"]
        gs["tested"] += tested
        gs["accepted"] += accepted_n
        policy.generator_stats[gen_type] = gs

    # ── Update category stats via EMA ──
    for cat, (tested, accepted_n) in cat_run.items():
        if cat not in policy.category_stats:
            policy.category_stats[cat] = {"tested": 0, "accepted": 0, "win_rate": 0.0}
        cs = policy.category_stats[cat]
        run_rate = accepted_n / tested if tested > 0 else 0.0
        if cs["tested"] == 0:
            cs["win_rate"] = run_rate
        else:
            cs["win_rate"] = EMA_ALPHA * run_rate + (1 - EMA_ALPHA) * cs["win_rate"]
        cs["tested"] += tested
        cs["accepted"] += accepted_n

    # ── Adapt budget split ──
    _adapt_budget(policy)

    # ── Update blacklist ──
    policy.runs_ingested += 1
    policy.ingested_since_review = getattr(policy, "_ingested_since_review", 0) + 1
    _update_blacklist(policy)

    # ── Normalize parameter weights (prevent drift to extreme values) ──
    _normalize_weights(policy.horizon_weights)
    _normalize_weights(policy.vol_weights)
    _normalize_weights(policy.strength_weights)

    save_policy(policy)
    return policy


def _adapt_budget(policy: HypothesisPolicy):
    """Shift budget split based on overall acceptance rate trends.

    High overall acceptance → exploit is working, invest more there.
    Low overall acceptance → current hypotheses are stale, explore more.
    The split responds to outcome quality, not generator identity.
    """
    gs = policy.generator_stats
    total_tested = sum(g.get("tested", 0) for g in gs.values())
    total_accepted = sum(g.get("accepted", 0) for g in gs.values())
    if total_tested < 30:
        return  # not enough data to adapt

    overall_rate = total_accepted / total_tested

    # High acceptance (>40%) means exploit is finding winners, grow it
    # Low acceptance (<20%) means the pool is stale, grow explore
    if overall_rate > 0.40:
        policy.exploit_pct = min(BUDGET_CEIL_PCT, policy.exploit_pct + 0.02)
        policy.random_pct = max(BUDGET_FLOOR_PCT, policy.random_pct - 0.02)
    elif overall_rate < 0.20:
        policy.explore_pct = min(BUDGET_CEIL_PCT, policy.explore_pct + 0.02)
        policy.exploit_pct = max(BUDGET_FLOOR_PCT, policy.exploit_pct - 0.02)

    # Renormalize to sum to 1.0
    total = policy.exploit_pct + policy.explore_pct + policy.random_pct
    if total > 0:
        policy.exploit_pct /= total
        policy.explore_pct /= total
        policy.random_pct /= total


def _update_blacklist(policy: HypothesisPolicy):
    """Add/remove hypothesis patterns from blacklist."""
    # Check signal pairs for blacklist candidates
    for pair_key, ps in policy.signal_pair_scores.items():
        tested = ps.get("tested", 0)
        accepted_n = ps.get("accepted", 0)
        if tested >= BLACKLIST_MIN_TESTS and accepted_n == 0:
            # Construct factory pattern from pair
            parts = pair_key.split("+")
            if len(parts) == 2:
                pattern = f"factory:ratio_{parts[0][:4]}_{parts[1][:4]}"
                if pattern not in policy.blacklist:
                    policy.blacklist.append(pattern)
                pattern2 = f"factory:diff_{parts[0][:4]}_{parts[1][:4]}"
                if pattern2 not in policy.blacklist:
                    policy.blacklist.append(pattern2)

    # Periodic review: remove blacklist entries that might be worth retesting
    review_interval = getattr(policy, "_ingested_since_review", 0)
    if review_interval >= BLACKLIST_REVIEW_INTERVAL:
        # Keep only entries with strong evidence (pair tested 10+ times)
        new_bl = []
        for pattern in policy.blacklist:
            # Check if the underlying pair still has 0 accepts
            still_dead = False
            for pair_key, ps in policy.signal_pair_scores.items():
                if any(p[:4] in pattern for p in pair_key.split("+")):
                    if ps.get("tested", 0) >= 10 and ps.get("accepted", 0) == 0:
                        still_dead = True
                        break
            if still_dead:
                new_bl.append(pattern)
        policy.blacklist = new_bl
        policy.ingested_since_review = 0


def _normalize_weights(weights: Dict[str, float]):
    """Normalize weight dict to sum to len(weights), preventing drift."""
    if not weights:
        return
    total = sum(weights.values())
    if total == 0:
        for k in weights:
            weights[k] = 1.0
        return
    target = len(weights)  # normalize to sum = N (so average weight = 1.0)
    scale = target / total
    for k in weights:
        weights[k] = max(0.1, weights[k] * scale)  # floor at 0.1


# ─── Bootstrap from existing reports ─────────────────────────────────

def ingest_all_reports(report_dir: Optional[str] = None) -> HypothesisPolicy:
    """
    Bootstrap a policy from all existing hypothesis report files.
    Processes reports in chronological order (by filename timestamp).
    """
    rdir = Path(report_dir) if report_dir else REPORT_DIR
    if not rdir.exists():
        print(f"  No report directory at {rdir}")
        return HypothesisPolicy()

    # Find all hypothesis report files, sort by timestamp in filename
    reports = sorted(rdir.glob("hypothesis_report_*.json"))
    if not reports:
        print("  No hypothesis reports found.")
        return HypothesisPolicy()

    print(f"  Found {len(reports)} hypothesis reports. Bootstrapping policy...")

    # Reset policy for clean bootstrap
    if POLICY_PATH.exists():
        POLICY_PATH.unlink()

    policy = HypothesisPolicy()
    for i, rp in enumerate(reports):
        report = _parse_report(str(rp))
        if report:
            n_results = len(report.get("results", []))
            n_accepted = report.get("accepted_count", 0)
            print(f"  [{i+1}/{len(reports)}] {rp.name}: "
                  f"{n_results} hyps, {n_accepted} accepted")
        policy = update_policy(str(rp))

    print(f"\n  Policy bootstrapped from {policy.runs_ingested} reports.")
    print(f"  Budget split: exploit={policy.exploit_pct:.1%} "
          f"explore={policy.explore_pct:.1%} random={policy.random_pct:.1%}")
    for gen, gs in policy.generator_stats.items():
        print(f"  {gen}: {gs['tested']} tested, {gs['accepted']} accepted, "
              f"win_rate={gs['win_rate']:.1%}")
    if policy.blacklist:
        print(f"  Blacklisted: {len(policy.blacklist)} patterns")

    return policy


# ─── CLI entry point ─────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "bootstrap":
        ingest_all_reports()
    elif len(sys.argv) > 1:
        p = update_policy(sys.argv[1])
        print(f"Policy updated. Runs ingested: {p.runs_ingested}")
    else:
        p = load_policy()
        if p.runs_ingested == 0:
            print("No policy exists yet. Run: python -m src.hypothesis_policy bootstrap")
        else:
            print(json.dumps(json.loads(POLICY_PATH.read_text()), indent=2))
