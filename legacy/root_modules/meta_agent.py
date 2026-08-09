"""
Meta-Agent — Hyperagents-style self-referential self-improvement layer.

Sits on top of the overnight research loop. After each round:
1. Reads experiment results (hypothesis outcomes, calibration, validation, arena)
2. Analyzes which categories/strategies are producing winners vs duds
3. Modifies task-agent parameters (hypothesis engine config, validation windows, etc.)
4. Modifies its OWN analysis criteria (what counts as "good", scoring weights, thresholds)

The key Hyperagents insight: the modification procedure itself is editable.
Both the task-agent config and the meta-agent config are JSON files that
the meta-agent can rewrite based on accumulated evidence.

Based on: Zhang et al., "Hyperagents" (arXiv:2603.19461, 2026)

State files:
    data/experiments/overnight/meta_agent_config.json   — meta-agent's own criteria
    data/experiments/overnight/task_agent_config.json    — parameters it sets for the task agent
    data/experiments/overnight/meta_history.json         — full modification log
"""

import json
import time
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

# ── Paths ────────────────────────────────────────────────────────────────

BASE_DIR = Path("data/experiments/overnight")
META_CONFIG_PATH = BASE_DIR / "meta_agent_config.json"
TASK_CONFIG_PATH = BASE_DIR / "task_agent_config.json"
META_HISTORY_PATH = BASE_DIR / "meta_history.json"


# ── Default configs ──────────────────────────────────────────────────────

DEFAULT_META_CONFIG = {
    "version": 1,
    "description": "Meta-agent analysis criteria — this file is self-modifiable",

    # How the meta-agent scores hypothesis categories
    "category_scoring": {
        "min_hypotheses_to_evaluate": 3,    # need N tested before judging a category
        "winner_rate_threshold": 0.15,       # category with <15% win rate gets deprioritized
        "strong_category_threshold": 0.40,   # category with >40% win rate gets boosted
        "stale_rounds_threshold": 3,         # if no new winners in N rounds, diversify
    },

    # How it decides to modify task-agent params
    "modification_criteria": {
        "min_rounds_before_modify": 2,       # don't modify until round 2+
        "convergence_sensitivity": 0.001,    # matches research_state default
        "validation_hr_floor": 0.48,         # below this, system is broken — expand search
        "validation_hr_ceiling": 0.55,       # above this, system is working — narrow search
        "ic_significance_threshold": 0.01,   # IC below this is noise
    },

    # Meta-agent's own self-modification rules
    "self_modification": {
        "enabled": True,
        "min_rounds_before_self_modify": 5,  # conservative — don't touch self until round 5
        "score_improvement_threshold": 0.02, # meta modifications must show 2pp improvement
        "max_self_modifications_per_run": 2, # safety cap — don't change too many things at once
        "revert_if_worse_after": 3,          # revert a self-modification if no improvement in 3 rounds
    },
}

DEFAULT_TASK_CONFIG = {
    "version": 1,
    "description": "Task-agent parameters — set by the meta-agent each round",

    # Hypothesis engine tuning
    "hypothesis_engine": {
        "category_weights": {
            "signal_selection": 1.0,
            "combination": 1.0,
            "regime": 1.0,
            "resolution": 1.0,
            "algorithm": 1.0,
            "event": 1.0,
            "cross_signal": 1.0,
        },
        "min_improvement_hr": 0.005,    # matches hypothesis_engine.py default
        "min_improvement_ic": 0.005,
        "n_permutations": 100,
    },

    # Validation tuning
    "validation": {
        "horizons": [10, 20, 50],
        "periods": [
            {"start": "2025-06-01", "end": "2025-12-31", "label": "H2-2025"},
            {"start": "2026-01-01", "end": "2026-03-20", "label": "Q1-2026"},
            {"start": "2025-06-01", "end": "2026-03-20", "label": "Full"},
        ],
    },

    # Calibration tuning
    "calibration": {
        "window_months": 6,
        "force_recal_round": 1,  # only force on round 1 by default
    },

    # Convergence tuning (the meta-agent can change when the system stops)
    "convergence": {
        "threshold": 0.001,
        "required_rounds": 3,
    },
}


# ── Data classes ─────────────────────────────────────────────────────────

@dataclass
class CategoryAnalysis:
    """Analysis of one hypothesis category's performance across rounds."""
    category: str
    total_tested: int = 0
    total_winners: int = 0
    win_rate: float = 0.0
    avg_delta_hr: float = 0.0
    avg_delta_ic: float = 0.0
    rounds_since_last_winner: int = 0
    recommendation: str = "maintain"  # boost | maintain | deprioritize | explore


@dataclass
class Modification:
    """A single modification made by the meta-agent."""
    round_num: int
    timestamp: str
    target: str         # "task_config" or "meta_config"
    path: str           # JSON path, e.g. "hypothesis_engine.category_weights.regime"
    old_value: Any = None
    new_value: Any = None
    reason: str = ""
    impact_after: Dict = field(default_factory=dict)  # filled in on subsequent rounds
    reverted: bool = False


@dataclass
class MetaAnalysisResult:
    """Output of one meta-analysis cycle."""
    round_num: int
    timestamp: str
    category_analyses: List[CategoryAnalysis]
    modifications_made: List[Modification]
    system_health: Dict     # overall assessment
    meta_score: float       # meta-agent's self-assessed effectiveness (0-1)


# ── Config I/O ───────────────────────────────────────────────────────────

def _load_json(path: Path, default: dict) -> dict:
    if not path.exists():
        return deepcopy(default)
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, KeyError):
        return deepcopy(default)


def _save_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


def load_meta_config() -> dict:
    return _load_json(META_CONFIG_PATH, DEFAULT_META_CONFIG)


def load_task_config() -> dict:
    return _load_json(TASK_CONFIG_PATH, DEFAULT_TASK_CONFIG)


def save_meta_config(config: dict):
    _save_json(META_CONFIG_PATH, config)


def save_task_config(config: dict):
    _save_json(TASK_CONFIG_PATH, config)


def load_meta_history() -> list:
    data = _load_json(META_HISTORY_PATH, {"modifications": [], "analyses": []})
    return data


def save_meta_history(history: dict):
    _save_json(META_HISTORY_PATH, history)


# ── Category extraction from hypothesis results ─────────────────────────

# Hypothesis IDs are like "A3", "C2", "G5" — first letter = category
CATEGORY_MAP = {
    "A": "signal_selection",
    "B": "combination",
    "C": "regime",
    "D": "resolution",
    "E": "algorithm",
    "F": "event",
    "G": "cross_signal",
}


def _extract_category(hypothesis_id: str) -> str:
    """Map hypothesis ID prefix to category name."""
    prefix = hypothesis_id[0].upper() if hypothesis_id else "?"
    return CATEGORY_MAP.get(prefix, "unknown")


# ── Core Meta-Agent ──────────────────────────────────────────────────────

class MetaAgent:
    """
    Self-referential meta-agent for the Raven overnight research loop.

    Two-layer self-modification:
    1. Modifies task-agent params (hypothesis weights, validation config, etc.)
    2. Modifies its own analysis criteria (what counts as good, when to act)

    Both layers are JSON configs that persist between runs.
    """

    def __init__(self):
        self.meta_config = load_meta_config()
        self.task_config = load_task_config()
        self.history = load_meta_history()
        self._modifications_this_round: List[Modification] = []

    # ── Phase 0: Pre-round analysis ──────────────────────────────────

    def pre_round(self, round_num: int, research_state: dict) -> dict:
        """Called BEFORE a research round. Returns modified task config.

        Reads accumulated state, decides if task-agent parameters should
        change for this round. Returns the task config to use.
        """
        meta_cfg = self.meta_config
        min_rounds = meta_cfg["modification_criteria"]["min_rounds_before_modify"]

        if round_num < min_rounds:
            print(f"  [MetaAgent] Round {round_num} < min_rounds ({min_rounds}), using defaults")
            return self.task_config

        # Analyze category effectiveness from research state
        categories = self._analyze_categories(research_state)

        # Adjust task-agent category weights based on analysis
        self._adjust_category_weights(round_num, categories)

        # Check if validation parameters need tuning
        self._check_validation_health(round_num, research_state)

        # Check convergence threshold tuning
        self._check_convergence_tuning(round_num, research_state)

        # Save updated task config
        save_task_config(self.task_config)

        if self._modifications_this_round:
            print(f"  [MetaAgent] Made {len(self._modifications_this_round)} modifications for round {round_num}")
            for mod in self._modifications_this_round:
                print(f"    ->{mod.path}: {mod.old_value} -> {mod.new_value} ({mod.reason})")

        return self.task_config

    # ── Phase 5: Post-round meta-analysis ────────────────────────────

    def post_round(self, round_num: int, round_results: dict, research_state: dict) -> MetaAnalysisResult:
        """Called AFTER a research round completes.

        Analyzes what happened, records modifications + outcomes,
        and optionally modifies its own analysis criteria (self-modification).
        """
        timestamp = datetime.now().isoformat()
        categories = self._analyze_categories(research_state)

        # Compute system health
        health = self._assess_system_health(round_results, research_state)

        # Score the meta-agent's own effectiveness
        meta_score = self._compute_meta_score(round_num, research_state)

        # Self-modification: can the meta-agent improve itself?
        self_mod_cfg = self.meta_config["self_modification"]
        if (
            self_mod_cfg["enabled"]
            and round_num >= self_mod_cfg["min_rounds_before_self_modify"]
        ):
            self._self_modify(round_num, meta_score, research_state)

        # Record analysis
        result = MetaAnalysisResult(
            round_num=round_num,
            timestamp=timestamp,
            category_analyses=categories,
            modifications_made=list(self._modifications_this_round),
            system_health=health,
            meta_score=meta_score,
        )

        # Persist history
        if "analyses" not in self.history:
            self.history["analyses"] = []
        if "modifications" not in self.history:
            self.history["modifications"] = []

        self.history["analyses"].append({
            "round": round_num,
            "timestamp": timestamp,
            "health": health,
            "meta_score": meta_score,
            "categories": [asdict(c) for c in categories],
        })

        for mod in self._modifications_this_round:
            self.history["modifications"].append(asdict(mod))

        save_meta_history(self.history)
        save_meta_config(self.meta_config)
        save_task_config(self.task_config)

        # Reset for next round
        self._modifications_this_round = []

        return result

    # ── Category analysis ────────────────────────────────────────────

    def _analyze_categories(self, research_state: dict) -> List[CategoryAnalysis]:
        """Analyze which hypothesis categories are producing winners."""
        # Aggregate across all symbols
        category_stats: Dict[str, Dict] = {}
        symbols = research_state.get("symbols", {})

        for sym, sym_state in symbols.items():
            accepted = sym_state.get("accepted_hypotheses", [])
            # Count winners per category from hypothesis names
            # Hypothesis names contain category info from their IDs
            for hyp_name in accepted:
                # Try to extract category from the hypothesis name pattern
                # Winners stored as names like "A3_drop_vpin", "C2_trending_only"
                cat = "unknown"
                if hyp_name and hyp_name[0].upper() in CATEGORY_MAP:
                    cat = CATEGORY_MAP[hyp_name[0].upper()]
                elif "_" in hyp_name:
                    # Fallback: try to infer from name
                    lower = hyp_name.lower()
                    if any(k in lower for k in ["drop", "only", "exclude", "include"]):
                        cat = "signal_selection"
                    elif any(k in lower for k in ["weight", "equal", "top"]):
                        cat = "combination"
                    elif any(k in lower for k in ["regime", "trend", "vol", "vix"]):
                        cat = "regime"
                    elif any(k in lower for k in ["horizon", "resolution", "h="]):
                        cat = "resolution"
                    elif any(k in lower for k in ["zscore", "rank", "norm"]):
                        cat = "algorithm"
                    elif any(k in lower for k in ["fomc", "event", "earnings"]):
                        cat = "event"
                    elif any(k in lower for k in ["agree", "cross", "interaction"]):
                        cat = "cross_signal"

                if cat not in category_stats:
                    category_stats[cat] = {"winners": 0, "tested": 0, "deltas": []}
                category_stats[cat]["winners"] += 1

        # Build per-category analyses
        scoring = self.meta_config["category_scoring"]
        analyses = []

        for cat_name in CATEGORY_MAP.values():
            stats = category_stats.get(cat_name, {"winners": 0, "tested": 0, "deltas": []})
            # Estimate tested count from category (45 hypotheses / 7 categories ≈ 6-7 each)
            estimated_tested = max(stats.get("tested", 6), 6)
            winners = stats["winners"]
            win_rate = winners / estimated_tested if estimated_tested > 0 else 0

            # Determine recommendation
            if estimated_tested < scoring["min_hypotheses_to_evaluate"]:
                rec = "explore"  # not enough data — explore more
            elif win_rate >= scoring["strong_category_threshold"]:
                rec = "boost"
            elif win_rate < scoring["winner_rate_threshold"]:
                rec = "deprioritize"
            else:
                rec = "maintain"

            analyses.append(CategoryAnalysis(
                category=cat_name,
                total_tested=estimated_tested,
                total_winners=winners,
                win_rate=round(win_rate, 3),
                recommendation=rec,
            ))

        return analyses

    # ── Task-agent modifications ─────────────────────────────────────

    def _adjust_category_weights(self, round_num: int, categories: List[CategoryAnalysis]):
        """Modify hypothesis engine category weights based on category analysis."""
        weights = self.task_config["hypothesis_engine"]["category_weights"]

        for cat in categories:
            if cat.category not in weights:
                continue

            old_weight = weights[cat.category]

            if cat.recommendation == "boost":
                new_weight = min(old_weight * 1.3, 2.0)  # cap at 2x
            elif cat.recommendation == "deprioritize":
                new_weight = max(old_weight * 0.7, 0.3)  # floor at 0.3x
            elif cat.recommendation == "explore":
                new_weight = max(old_weight, 1.0)  # at least default weight
            else:
                continue  # maintain = no change

            if abs(new_weight - old_weight) > 0.01:
                new_weight = round(new_weight, 3)
                weights[cat.category] = new_weight
                self._record_modification(
                    round_num=round_num,
                    target="task_config",
                    path=f"hypothesis_engine.category_weights.{cat.category}",
                    old_value=old_weight,
                    new_value=new_weight,
                    reason=f"{cat.recommendation}: win_rate={cat.win_rate:.1%} "
                           f"({cat.total_winners}/{cat.total_tested})",
                )

    def _check_validation_health(self, round_num: int, research_state: dict):
        """If validation HR is consistently bad, expand search parameters."""
        criteria = self.meta_config["modification_criteria"]
        symbols = research_state.get("symbols", {})

        # Get latest validation HRs across symbols
        latest_hrs = []
        for sym, sym_state in symbols.items():
            history = sym_state.get("validation_history", [])
            if not history:
                continue
            latest = history[-1].get("results", {})
            hrs = [v.get("hr", 0.5) for v in latest.values() if isinstance(v, dict) and "hr" in v]
            latest_hrs.extend(hrs)

        if not latest_hrs:
            return

        avg_hr = sum(latest_hrs) / len(latest_hrs)

        # If system is underperforming — loosen thresholds to explore more
        if avg_hr < criteria["validation_hr_floor"]:
            old_min_hr = self.task_config["hypothesis_engine"]["min_improvement_hr"]
            new_min_hr = max(old_min_hr * 0.5, 0.001)  # lower the bar
            if new_min_hr != old_min_hr:
                self.task_config["hypothesis_engine"]["min_improvement_hr"] = new_min_hr
                self._record_modification(
                    round_num=round_num,
                    target="task_config",
                    path="hypothesis_engine.min_improvement_hr",
                    old_value=old_min_hr,
                    new_value=new_min_hr,
                    reason=f"avg_hr={avg_hr:.3f} < floor={criteria['validation_hr_floor']}. "
                           f"Lowering acceptance bar to find more hypotheses.",
                )

        # If system is performing well — tighten thresholds to be more selective
        elif avg_hr > criteria["validation_hr_ceiling"]:
            old_min_hr = self.task_config["hypothesis_engine"]["min_improvement_hr"]
            new_min_hr = min(old_min_hr * 1.5, 0.02)  # raise the bar
            if new_min_hr != old_min_hr:
                self.task_config["hypothesis_engine"]["min_improvement_hr"] = round(new_min_hr, 4)
                self._record_modification(
                    round_num=round_num,
                    target="task_config",
                    path="hypothesis_engine.min_improvement_hr",
                    old_value=old_min_hr,
                    new_value=round(new_min_hr, 4),
                    reason=f"avg_hr={avg_hr:.3f} > ceiling={criteria['validation_hr_ceiling']}. "
                           f"Raising bar — only accept strong hypotheses now.",
                )

    def _check_convergence_tuning(self, round_num: int, research_state: dict):
        """If convergence is premature (low HR), raise the threshold."""
        criteria = self.meta_config["modification_criteria"]
        conv_history = research_state.get("convergence_history", [])

        if len(conv_history) < 2:
            return

        # If we converged but HR is still below floor — convergence was premature
        recent_deltas = [c.get("avg_delta", 0) for c in conv_history[-3:]]
        is_converging = all(d < criteria["convergence_sensitivity"] for d in recent_deltas)

        if is_converging:
            # Check if HR is actually good enough to stop
            symbols = research_state.get("symbols", {})
            all_hrs = []
            for sym_state in symbols.values():
                history = sym_state.get("validation_history", [])
                if history:
                    latest = history[-1].get("results", {})
                    hrs = [v.get("hr", 0.5) for v in latest.values()
                           if isinstance(v, dict) and "hr" in v]
                    all_hrs.extend(hrs)

            if all_hrs:
                avg_hr = sum(all_hrs) / len(all_hrs)
                if avg_hr < criteria["validation_hr_floor"]:
                    # Premature convergence — tighten threshold
                    old_thresh = self.task_config["convergence"]["threshold"]
                    new_thresh = old_thresh * 0.5  # make it harder to converge
                    self.task_config["convergence"]["threshold"] = new_thresh
                    self._record_modification(
                        round_num=round_num,
                        target="task_config",
                        path="convergence.threshold",
                        old_value=old_thresh,
                        new_value=new_thresh,
                        reason=f"Premature convergence: avg_hr={avg_hr:.3f} below floor. "
                               f"Tightening threshold so system keeps searching.",
                    )

    # ── Self-modification (the Hyperagents key insight) ──────────────

    def _self_modify(self, round_num: int, meta_score: float, research_state: dict):
        """Modify the meta-agent's own analysis criteria.

        This is the critical Hyperagents mechanism: the improvement procedure
        itself is editable. The meta-agent can change what it considers
        "good", how aggressively it modifies, and when it acts.
        """
        self_cfg = self.meta_config["self_modification"]
        max_mods = self_cfg["max_self_modifications_per_run"]
        self_mods_made = 0

        # Check if recent modifications are actually helping
        recent_analyses = self.history.get("analyses", [])[-5:]
        if len(recent_analyses) < 3:
            return

        recent_scores = [a.get("meta_score", 0.5) for a in recent_analyses]
        score_trend = recent_scores[-1] - recent_scores[0] if len(recent_scores) >= 2 else 0

        # If meta-score is declining — the meta-agent's criteria are wrong
        if score_trend < -self_cfg["score_improvement_threshold"] and self_mods_made < max_mods:
            # Become more conservative — raise the min_rounds_before_modify
            old_val = self.meta_config["modification_criteria"]["min_rounds_before_modify"]
            new_val = min(old_val + 1, 5)
            if new_val != old_val:
                self.meta_config["modification_criteria"]["min_rounds_before_modify"] = new_val
                self._record_modification(
                    round_num=round_num,
                    target="meta_config",
                    path="modification_criteria.min_rounds_before_modify",
                    old_value=old_val,
                    new_value=new_val,
                    reason=f"Meta-score declining ({score_trend:+.3f}). "
                           f"Becoming more conservative — waiting longer before modifying.",
                )
                self_mods_made += 1

        # If meta-score is improving — the meta-agent's criteria are working
        elif score_trend > self_cfg["score_improvement_threshold"] and self_mods_made < max_mods:
            # Become more aggressive — lower thresholds
            old_val = self.meta_config["category_scoring"]["winner_rate_threshold"]
            new_val = max(old_val - 0.02, 0.05)
            if new_val != old_val:
                self.meta_config["category_scoring"]["winner_rate_threshold"] = round(new_val, 3)
                self._record_modification(
                    round_num=round_num,
                    target="meta_config",
                    path="category_scoring.winner_rate_threshold",
                    old_value=old_val,
                    new_value=round(new_val, 3),
                    reason=f"Meta-score improving ({score_trend:+.3f}). "
                           f"Lowering deprioritization threshold — being more patient with categories.",
                )
                self_mods_made += 1

        # Check if any prior self-modifications should be reverted
        revert_after = self_cfg["revert_if_worse_after"]
        prior_mods = [m for m in self.history.get("modifications", [])
                      if m.get("target") == "meta_config" and not m.get("reverted")]

        for mod in prior_mods:
            mod_round = mod.get("round_num", 0)
            if round_num - mod_round >= revert_after:
                # Check if things improved since this modification
                analyses_since = [a for a in self.history.get("analyses", [])
                                  if a.get("round", 0) > mod_round]
                if analyses_since:
                    scores_since = [a.get("meta_score", 0.5) for a in analyses_since]
                    if len(scores_since) >= 2 and scores_since[-1] < scores_since[0]:
                        # Things got worse — revert
                        if self_mods_made < max_mods:
                            self._revert_modification(round_num, mod)
                            self_mods_made += 1

    def _revert_modification(self, round_num: int, mod: dict):
        """Revert a prior modification."""
        target = mod.get("target")
        path = mod.get("path", "")
        old_value = mod.get("old_value")

        if target == "meta_config":
            config = self.meta_config
        elif target == "task_config":
            config = self.task_config
        else:
            return

        # Navigate to the path and restore old value
        parts = path.split(".")
        obj = config
        for part in parts[:-1]:
            obj = obj.get(part, {})
        if parts:
            current = obj.get(parts[-1])
            obj[parts[-1]] = old_value

            self._record_modification(
                round_num=round_num,
                target=target,
                path=path,
                old_value=current,
                new_value=old_value,
                reason=f"REVERT: modification from round {mod.get('round_num')} "
                       f"didn't improve meta-score after {round_num - mod.get('round_num', 0)} rounds",
            )

            # Mark original as reverted
            mod["reverted"] = True

    # ── Health & scoring ─────────────────────────────────────────────

    def _assess_system_health(self, round_results: dict, research_state: dict) -> dict:
        """Compute an overall system health assessment."""
        symbols_data = round_results.get("symbols", {})
        health = {
            "symbols_processed": len(symbols_data),
            "errors": [],
            "avg_hr": 0.0,
            "avg_ic": 0.0,
            "total_winners": 0,
            "arena_profitable_agents": 0,
        }

        hrs, ics = [], []
        for sym, data in symbols_data.items():
            # Check for errors in any phase
            for phase in ["hypothesis", "calibration", "validation", "arena"]:
                phase_data = data.get(phase, {})
                if isinstance(phase_data, dict) and "error" in phase_data:
                    health["errors"].append(f"{sym}/{phase}: {phase_data['error']}")

            # Hypothesis winners
            hyp = data.get("hypothesis", {})
            health["total_winners"] += len(hyp.get("winners", []))

            # Validation metrics
            val = data.get("validation", {})
            for key, metrics in val.items():
                if isinstance(metrics, dict) and "hr" in metrics:
                    hrs.append(metrics["hr"])
                    ics.append(metrics.get("ic", 0))

            # Arena
            arena = data.get("arena", {})
            if arena.get("best_pnl", 0) > 0:
                health["arena_profitable_agents"] += 1

        health["avg_hr"] = round(sum(hrs) / len(hrs), 4) if hrs else 0.5
        health["avg_ic"] = round(sum(ics) / len(ics), 4) if ics else 0.0
        health["status"] = (
            "healthy" if health["avg_hr"] > 0.50 and not health["errors"]
            else "degraded" if health["avg_hr"] > 0.48
            else "unhealthy"
        )

        return health

    def _compute_meta_score(self, round_num: int, research_state: dict) -> float:
        """Score the meta-agent's own effectiveness (0-1).

        Based on:
        - Are modifications leading to improvement over time?
        - Is the system finding new hypotheses or stagnating?
        - Are category weights correlating with actual category performance?
        """
        score = 0.5  # baseline

        # Component 1: HR improvement trend (weight: 0.4)
        symbols = research_state.get("symbols", {})
        hr_trends = []
        for sym_state in symbols.values():
            history = sym_state.get("validation_history", [])
            if len(history) >= 2:
                prev_hrs = [v.get("hr", 0.5) for v in history[-2].get("results", {}).values()
                           if isinstance(v, dict) and "hr" in v]
                curr_hrs = [v.get("hr", 0.5) for v in history[-1].get("results", {}).values()
                           if isinstance(v, dict) and "hr" in v]
                if prev_hrs and curr_hrs:
                    hr_trends.append(max(curr_hrs) - max(prev_hrs))

        if hr_trends:
            avg_trend = sum(hr_trends) / len(hr_trends)
            # Positive trend = good, negative = bad
            score += 0.4 * max(min(avg_trend / 0.02, 1.0), -1.0)

        # Component 2: New hypothesis discovery (weight: 0.3)
        total_accepted = sum(
            len(s.get("accepted_hypotheses", []))
            for s in symbols.values()
        )
        # More accepted hypotheses relative to rounds = better exploration
        discovery_rate = total_accepted / max(round_num, 1)
        score += 0.3 * min(discovery_rate / 5.0, 1.0)  # 5 per round = max score

        # Component 3: Modification success rate (weight: 0.3)
        mods = self.history.get("modifications", [])
        if mods:
            reverted = sum(1 for m in mods if m.get("reverted"))
            success_rate = 1.0 - (reverted / len(mods))
            score += 0.3 * success_rate
        else:
            score += 0.15  # neutral if no modifications yet

        return round(max(0.0, min(1.0, score)), 3)

    # ── Helpers ──────────────────────────────────────────────────────

    def _record_modification(self, round_num: int, target: str, path: str,
                             old_value: Any, new_value: Any, reason: str):
        """Record a modification for history tracking."""
        mod = Modification(
            round_num=round_num,
            timestamp=datetime.now().isoformat(),
            target=target,
            path=path,
            old_value=old_value,
            new_value=new_value,
            reason=reason,
        )
        self._modifications_this_round.append(mod)

    def summary(self) -> str:
        """Human-readable summary of meta-agent state."""
        mods = self.history.get("modifications", [])
        analyses = self.history.get("analyses", [])
        latest_score = analyses[-1].get("meta_score", "?") if analyses else "?"

        lines = [
            f"Meta-Agent Status",
            f"  Config version: meta={self.meta_config.get('version')}, task={self.task_config.get('version')}",
            f"  Total modifications: {len(mods)} ({sum(1 for m in mods if m.get('reverted'))} reverted)",
            f"  Analyses completed: {len(analyses)}",
            f"  Latest meta-score: {latest_score}",
        ]

        # Show current category weights
        weights = self.task_config.get("hypothesis_engine", {}).get("category_weights", {})
        if weights:
            lines.append(f"  Category weights:")
            for cat, w in sorted(weights.items()):
                marker = "^" if w > 1.0 else "v" if w < 1.0 else "="
                lines.append(f"    {cat}: {w:.2f} {marker}")

        return "\n".join(lines)
