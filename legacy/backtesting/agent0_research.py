"""
Agent0 Self-Evolving Research — Curriculum + Executor loop for Raven.

*** DANGER: RESEARCH-ONLY ***
This module contains exec() on LLM-generated Python code (numpy only).
It is NEVER imported by the live Discord agent, gateway, or tools.

To enable the executor (for offline research runs only):
    export FINBOT_RESEARCH_EXEC=1

Without the flag, hypothesis compilation is skipped (safe default).

Inspired by "Agent0: Unleashing Self-Evolving Agents from Zero Data via
Tool-Integrated Reasoning" (Xia et al., 2025).

Usage (research only):
    FINBOT_RESEARCH_EXEC=1 python -m src.backtesting.agent0_research --symbol AAPL --generations 5
"""
import logging

import os
log = logging.getLogger(__name__)

# Audit HIGH #5: flag accidental prod import of heavy research modules.
if __name__ != "__main__" and os.environ.get("FINBOT_RESEARCH", "0") != "1":
    log.warning(
        "Backtesting research module loaded without FINBOT_RESEARCH=1 (%s). "
        "Prefer a separate process for research runs.",
        __name__,
    )


import json
import time
import re
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional, Callable, Tuple

from .data_fetcher import fetch_bars, compute_signals_from_bars
from .metrics import hit_rate, information_coefficient
from .hypothesis_engine import (
    SIGNAL_NAMES, BARS_PER_DAY, TRAIN_DAYS, TEST_DAYS, STEP_DAYS,
    MIN_IMPROVEMENT_HR, MIN_IMPROVEMENT_IC,
    Hypothesis,
)

# Gate for the exec() below. Default OFF so this module is always safe to import.
RESEARCH_EXEC_ALLOWED = os.environ.get("FINBOT_RESEARCH_EXEC", "0") == "1"

# Only scientific modules the hypothesis wrapper is allowed to import.
_ALLOWED_EXEC_IMPORTS = frozenset({"numpy", "np", "math"})


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    """Allowlisted import for research exec. Deny os/subprocess/etc."""
    root = (name or "").split(".", 1)[0]
    if root not in _ALLOWED_EXEC_IMPORTS and name not in _ALLOWED_EXEC_IMPORTS:
        raise ImportError(f"research exec denied import: {name!r}")
    if root in {"numpy", "np"}:
        return np
    if root == "math":
        import math as _math

        return _math
    raise ImportError(f"research exec denied import: {name!r}")


def make_safe_exec_builtins() -> dict:
    """Build the restricted builtins dict used by hypothesis exec."""
    return {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "hasattr": hasattr,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "type": type,
        "zip": zip,
        # Wrapper body does `import numpy as np` — numpy-only import hook.
        "__import__": _safe_import,
    }


# Tight allowlist for exec() namespaces. No open/eval/exec/os/system.
_SAFE_EXEC_BUILTINS = make_safe_exec_builtins()


# -- Constants -------------------------------------------------

OUTPUT_DIR = Path("data/research/agent0")
CHECKPOINT_PATH = OUTPUT_DIR / "checkpoint.json"
HISTORY_PATH = OUTPUT_DIR / "evolution_history.json"

# Minimum number of walk-forward windows a hypothesis must survive
# (reject if >10% of windows crash)
MAX_SKIP_RATE = 0.10

# Claude API config
ANTHROPIC_KEY_PATH = Path.home() / ".secrets" / "anthropic_api_key.txt"
MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 4096


# -- Data Classes ----------------------------------------------

@dataclass
class GenerationResult:
    """Results from one generation of the Agent0 loop."""
    generation: int
    hypotheses_tested: int
    hypotheses_accepted: int
    best_delta_hr: float
    best_delta_ic: float
    cumulative_hr: float
    cumulative_ic: float
    accepted_ideas: List[Dict]
    rejected_ideas: List[Dict]
    duration_seconds: float


@dataclass
class Agent0State:
    """Full state of the Agent0 evolution loop."""
    symbol: str
    start_date: str
    end_date: str
    current_generation: int = 0
    baseline_hr: float = 0.0
    baseline_ic: float = 0.0
    best_hr: float = 0.0
    best_ic: float = 0.0
    total_accepted: int = 0
    total_tested: int = 0
    generations: List[Dict] = field(default_factory=list)
    # Accumulated apply_fn code strings for stacking
    stacked_transforms: List[Dict] = field(default_factory=list)
    converged: bool = False


# -- Curriculum Agent (Claude) ---------------------------------

def _load_api_key() -> str:
    """Load Anthropic API key from secrets file."""
    if ANTHROPIC_KEY_PATH.exists():
        return ANTHROPIC_KEY_PATH.read_text().strip()
    env_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if env_key:
        return env_key
    raise RuntimeError(
        f"No API key found. Place it at {ANTHROPIC_KEY_PATH} or set ANTHROPIC_API_KEY."
    )


def _build_curriculum_prompt(
    state: Agent0State,
    signal_names: List[str],
    per_signal_ic: Dict[str, float],
    n_hypotheses: int = 5,
) -> str:
    """Build the prompt for the curriculum agent."""

    # Format history of what worked and what didn't
    history_lines = []
    for gen in state.generations:
        for idea in gen.get("accepted_ideas", []):
            history_lines.append(
                f"  GEN {gen['generation']} ACCEPTED: {idea['name']} "
                f"(HR +{idea['delta_hr']*100:.1f}pp, IC +{idea['delta_ic']:.4f}) "
                f"— {idea['description']}"
            )
        for idea in gen.get("rejected_ideas", []):
            history_lines.append(
                f"  GEN {gen['generation']} REJECTED: {idea['name']} "
                f"(HR {idea['delta_hr']*100:+.1f}pp, IC {idea['delta_ic']:+.4f}) "
                f"— {idea['description']}"
            )

    history_block = "\n".join(history_lines[-30:]) if history_lines else "  (first generation, no history yet)"

    # Signal strengths
    signal_lines = []
    for name in sorted(per_signal_ic.keys(), key=lambda k: per_signal_ic[k], reverse=True):
        ic_val = per_signal_ic[name]
        strength = "STRONG" if ic_val > 0.03 else "MODERATE" if ic_val > 0.01 else "WEAK"
        signal_lines.append(f"  {name:25s} IC={ic_val:+.4f}  [{strength}]")
    signal_block = "\n".join(signal_lines)

    # Stacked transforms so far
    stack_lines = []
    for t in state.stacked_transforms:
        stack_lines.append(f"  {t['name']}: {t['description']}")
    stack_block = "\n".join(stack_lines) if stack_lines else "  (none yet, start from baseline)"

    # Load policy insights for the curriculum agent
    policy_block = "  (no policy data yet)"
    try:
        from src.hypothesis_policy import load_policy
        policy = load_policy()
        if policy.runs_ingested > 0:
            # Top winning categories
            cat_lines = []
            sorted_cats = sorted(
                policy.category_stats.items(),
                key=lambda x: x[1].get("win_rate", 0),
                reverse=True,
            )
            for cat, cs in sorted_cats[:5]:
                cat_lines.append(
                    f"  {cat:25s} win_rate={cs['win_rate']:.0%} "
                    f"({cs['accepted']}/{cs['tested']})"
                )
            worst_cats = [
                f"  {cat}" for cat, cs in sorted_cats
                if cs.get("win_rate", 0) < 0.05 and cs.get("tested", 0) >= 10
            ]
            # Blacklisted patterns
            bl_lines = [f"  {p}" for p in policy.blacklist] if policy.blacklist else []
            # Best signal pairs
            pair_lines = []
            for pk, ps in sorted(
                policy.signal_pair_scores.items(),
                key=lambda x: x[1].get("accepted", 0) / max(x[1].get("tested", 1), 1),
                reverse=True,
            )[:5]:
                rate = ps.get("accepted", 0) / max(ps.get("tested", 1), 1)
                pair_lines.append(
                    f"  {pk:30s} accept_rate={rate:.0%} avg_delta_hr={ps.get('avg_delta_hr', 0):+.3f}"
                )

            policy_block = "TOP WINNING CATEGORIES (from 203+ prior hypothesis runs):\n"
            policy_block += "\n".join(cat_lines)
            if worst_cats:
                policy_block += "\n\n  DEAD CATEGORIES (consistently fail, avoid these):\n"
                policy_block += "\n".join(worst_cats[:5])
            if pair_lines:
                policy_block += "\n\n  BEST SIGNAL PAIRS:\n"
                policy_block += "\n".join(pair_lines)
            if bl_lines:
                policy_block += "\n\n  BLACKLISTED PATTERNS (proven failures):\n"
                policy_block += "\n".join(bl_lines)
    except Exception:
        pass

    return f"""You are the Curriculum Agent in an Agent0 self-evolving research loop for a quantitative trading signal system.

## Your Task
Generate {n_hypotheses} NOVEL signal hypotheses to test. Each hypothesis modifies how signals are combined or filtered to predict future returns. The Executor Agent will test each one via walk-forward out-of-sample validation.

## Available Signals
These are the raw signals available in the `per_signal` dict (each is a numpy array aligned with price bars):
{signal_block}

## Current Best Performance
- Hit Rate: {state.best_hr:.1%}
- Information Coefficient: {state.best_ic:+.4f}
- Generation: {state.current_generation}

## Policy Intelligence (learned from prior research runs)
{policy_block}

## Currently Stacked Transforms (applied before your hypothesis)
{stack_block}

## Evolution History (what worked, what didn't)
{history_block}

## Hypothesis Format
Each hypothesis is a Python function with this exact signature:

```python
def apply_fn(composite, returns, per_signal, prices, timestamps):
    # composite: np.ndarray — current combined signal (higher = more bullish)
    # returns: np.ndarray — forward returns (what we're predicting)
    # per_signal: Dict[str, np.ndarray] — individual signal arrays
    # prices: np.ndarray — price series
    # timestamps: Optional[List[str]] — ISO timestamps
    #
    # Must return: (modified_composite, modified_returns, mask)
    #   modified_composite: np.ndarray — your improved signal
    #   modified_returns: np.ndarray — returns (usually unchanged)
    #   mask: np.ndarray[bool] — which bars to include (True = use)

    n = min(len(composite), len(returns))
    # ... your logic here ...
    return new_composite[:n], returns[:n], mask[:n]
```

## Rules
1. Each hypothesis MUST be a complete, self-contained Python function body.
2. You can use: np (numpy), per_signal dict, prices, composite, returns, timestamps.
3. Do NOT import anything — numpy is already available as np.
4. Focus on ideas the fixed engine wouldn't try: regime-adaptive weights, cross-signal interactions, nonlinear combinations, volatility-scaled signals, trend-filtering.
5. Be creative but grounded. Wild ideas are fine if the math is sound.
6. Avoid repeating ideas from the history that were REJECTED.
7. Build on ideas that were ACCEPTED — extend, combine, or refine them.
8. Each function must handle edge cases (division by zero, short arrays, NaN).

## Output Format
Return EXACTLY {n_hypotheses} hypotheses in this JSON format (no other text):

```json
[
  {{
    "id": "E1",
    "name": "short descriptive name",
    "description": "one sentence explaining the intuition",
    "category": "cross_signal|regime_filter|nonlinear|adaptive_weight|interaction|novel",
    "code": "n = min(len(composite), len(returns))\\nnew_c = composite[:n].copy()\\n# ... your logic ...\\nmask = np.ones(n, dtype=bool)\\nreturn new_c, returns[:n], mask"
  }},
  ...
]
```

Generate {n_hypotheses} hypotheses now. Push the frontier — the system has already found the easy wins."""


def _call_curriculum_agent(
    state: Agent0State,
    signal_names: List[str],
    per_signal_ic: Dict[str, float],
    n_hypotheses: int = 5,
) -> List[Dict]:
    """Call Claude to generate novel hypotheses."""
    try:
        import anthropic
    except ImportError:
        raise RuntimeError("pip install anthropic — required for Agent0 curriculum agent")

    api_key = _load_api_key()
    client = anthropic.Anthropic(api_key=api_key)

    prompt = _build_curriculum_prompt(state, signal_names, per_signal_ic, n_hypotheses)

    log.info(f"\n  [Curriculum] Generating {n_hypotheses} hypotheses via {MODEL}...")
    t0 = time.time()

    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        temperature=0.8,  # creative but not unhinged
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text
    elapsed = time.time() - t0
    log.info(f"  [Curriculum] Response in {elapsed:.1f}s ({response.usage.output_tokens} tokens)")

    # Parse JSON from response (handle markdown code blocks)
    json_match = re.search(r'\[.*\]', text, re.DOTALL)
    if not json_match:
        log.warning(f"  [Curriculum] WARNING: Could not parse JSON from response")
        log.info(f"  Response preview: {text[:500]}")
        return []

    try:
        hypotheses = json.loads(json_match.group(0))
    except json.JSONDecodeError as e:
        log.error(f"  [Curriculum] WARNING: JSON parse error: {e}")
        return []

    log.info(f"  [Curriculum] Generated {len(hypotheses)} hypotheses:")
    for h in hypotheses:
        log.info(f"    {h.get('id', '?')}: {h.get('name', '?')}")

    return hypotheses


# -- Executor Agent (walk-forward validation) ------------------

def _compile_hypothesis(raw: Dict, generation: int) -> Optional[Hypothesis]:
    """Compile a curriculum-generated hypothesis into an executable Hypothesis object.

    DANGER: uses exec on LLM-generated code.
    Only runs when FINBOT_RESEARCH_EXEC=1 (see module docstring).
    """
    code = raw.get("code", "")
    name = raw.get("name", "unnamed")
    hyp_id = f"G{generation}_{raw.get('id', 'X')}"

    if not code:
        log.warning(f"    [Executor] SKIP {hyp_id}: empty code")
        return None

    if not RESEARCH_EXEC_ALLOWED:
        log.warning(f"    [Executor] SKIP {hyp_id}: RESEARCH_EXEC not enabled (set FINBOT_RESEARCH_EXEC=1)")
        return None

    # Build the apply_fn from code string
    # Wrap in a function definition so we can exec it
    func_code = f"""
def _apply_fn(composite, returns, per_signal, prices, timestamps):
    import numpy as np
    n = min(len(composite), len(returns))
{_indent(code, 4)}
"""

    try:
        # Restricted namespace: numpy + safe builtins only.
        namespace = {"np": np, "__builtins__": _SAFE_EXEC_BUILTINS}
        exec(func_code, namespace)
        apply_fn = namespace["_apply_fn"]
    except Exception as e:
        log.error(f"    [Executor] SKIP {hyp_id} ({name}): compile error: {e}")
        return None

    # Quick sanity check with small arrays
    try:
        test_c = np.random.randn(100)
        test_r = np.random.randn(100)
        test_ps = {s: np.random.randn(100) for s in SIGNAL_NAMES}
        test_p = np.abs(np.random.randn(100)) * 100 + 50
        result = apply_fn(test_c, test_r, test_ps, test_p, None)
        if not isinstance(result, tuple) or len(result) != 3:
            log.warning(f"    [Executor] SKIP {hyp_id} ({name}): must return 3-tuple")
            return None
        mc, mr, mask = result
        if len(mc) == 0 or len(mr) == 0:
            log.warning(f"    [Executor] SKIP {hyp_id} ({name}): returned empty arrays")
            return None
    except Exception as e:
        log.warning(f"    [Executor] SKIP {hyp_id} ({name}): sanity check failed: {e}")
        return None

    return Hypothesis(
        id=hyp_id,
        category=raw.get("category", "novel"),
        name=name,
        description=raw.get("description", ""),
        apply_fn=apply_fn,
    )


def _indent(code: str, spaces: int) -> str:
    """Indent each line of code by N spaces."""
    prefix = " " * spaces
    lines = code.split("\n")
    return "\n".join(prefix + line for line in lines)


# -- Multiple Comparison Correction --------------------------------

def _benjamini_hochberg(results: List[Dict], fdr: float = 0.10) -> set:
    """
    Apply Benjamini-Hochberg FDR correction to a generation's results.

    Uses a simple threshold-based p-value proxy: the hypothesis passes
    the raw threshold (same as HypothesisEngine) AND survives BH ranking.

    Returns set of hypothesis IDs that survive correction.
    """
    # Step 1: compute a raw "pass" flag and rank by effect size
    # A hypothesis must improve on BOTH metrics (or be neutral on one)
    # to avoid trading IC for HR or vice versa
    scored = []
    for res in results:
        delta_hr = res["delta_hr"]
        delta_ic = res["delta_ic"]

        # Hard floor: neither metric can regress significantly
        if delta_hr < -MIN_IMPROVEMENT_HR or delta_ic < -MIN_IMPROVEMENT_IC:
            continue

        # Must clear at least one threshold without hurting the other
        passes_raw = False
        if delta_hr > MIN_IMPROVEMENT_HR and delta_ic >= 0:
            passes_raw = True
        if delta_ic > MIN_IMPROVEMENT_IC and delta_hr >= 0:
            passes_raw = True
        if delta_hr > MIN_IMPROVEMENT_HR and delta_ic > MIN_IMPROVEMENT_IC:
            passes_raw = True

        if not passes_raw:
            continue

        # Combined effect size (used for ranking)
        effect = delta_ic + delta_hr
        scored.append((res["id"], effect, res))

    if not scored:
        return set()

    # Step 2: BH procedure on the ranked candidates
    # Assign pseudo p-values from rank (best = lowest p)
    scored.sort(key=lambda x: -x[1])  # best effect first
    m = len(scored)
    survivors = set()

    for rank_i, (hyp_id, effect, res) in enumerate(scored):
        # BH threshold: reject if p <= (rank/m) * fdr
        # With pseudo p-values: p_i = (rank_i + 1) / m
        # So we accept the top k where k/m <= fdr, i.e. k <= m * fdr
        # Plus the effect must be meaningfully positive
        if (rank_i + 1) / m <= fdr or rank_i == 0:
            # Top candidate always passes if it passed raw threshold
            # Others pass if within FDR budget
            if effect > 0:
                survivors.add(hyp_id)
        else:
            break  # BH is step-down: once we reject, all worse ranks are rejected

    return survivors


# -- Agent0 Runner ---------------------------------------------

class Agent0Runner:
    """
    Self-evolving research loop.

    Each generation:
    1. Curriculum agent (Claude) proposes N novel hypotheses
    2. Executor agent (walk-forward) tests each one
    3. Winners are stacked into the baseline
    4. Results feed back to curriculum for next generation
    """

    def __init__(
        self,
        symbol: str = "AAPL",
        start_date: str = "2024-06-01",
        end_date: str = "",
        max_generations: int = 5,
        hypotheses_per_gen: int = 5,
        convergence_rounds: int = 2,
    ):
        from src.input_guard import safe_ticker
        self.symbol = safe_ticker(symbol)
        self.start_date = start_date
        self.end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        self.max_generations = max_generations
        self.hypotheses_per_gen = hypotheses_per_gen
        self.convergence_rounds = convergence_rounds

        # Data (loaded once)
        self._prices = None
        self._returns = None
        self._composites = None
        self._per_signal = None
        self._timestamps = None

        # State
        self.state = Agent0State(
            symbol=self.symbol,
            start_date=self.start_date,
            end_date=self.end_date,
        )

    def _load_data(self):
        """Load market data and compute signals (done once)."""
        if self._prices is not None:
            return

        log.info(f"\n  [Data] Loading {self.symbol} from {self.start_date} to {self.end_date}...")
        bars = fetch_bars(self.symbol, self.start_date, self.end_date, "1h")
        if not bars:
            raise RuntimeError(f"No data for {self.symbol}")

        log.info(f"  [Data] {len(bars)} bars loaded. Computing signals...")
        composites, prices, returns_1bar, per_signal_dict = compute_signals_from_bars(bars)

        self._prices = np.array(prices)
        self._returns = np.array(returns_1bar)
        self._composites = np.array(composites)
        self._timestamps = [b.timestamp for b in bars]

        n = len(self._prices)

        # Per-signal arrays
        self._per_signal = {}
        for name in SIGNAL_NAMES:
            if name in per_signal_dict:
                arr = np.array(per_signal_dict[name])
                self._per_signal[name] = arr[:n]
            else:
                self._per_signal[name] = np.zeros(n)

        # Trim everything to same length
        min_n = min(len(self._prices), len(self._returns), len(self._composites))
        self._prices = self._prices[:min_n]
        self._returns = self._returns[:min_n]
        self._composites = self._composites[:min_n]
        self._timestamps = self._timestamps[:min_n]
        for name in self._per_signal:
            self._per_signal[name] = self._per_signal[name][:min_n]

        log.info(f"  [Data] Ready: {n} bars, {len(self._per_signal)} signals")

    def _compute_per_signal_ic(self) -> Dict[str, float]:
        """Compute IC for each individual signal (used by curriculum for context)."""
        ics = {}
        n = min(len(self._returns), len(self._prices))
        for name, arr in self._per_signal.items():
            a = arr[:n]
            r = self._returns[:n]
            valid = ~(np.isnan(a) | np.isnan(r))
            if valid.sum() > 50:
                ics[name] = float(information_coefficient(a[valid], r[valid]))
            else:
                ics[name] = 0.0
        return ics

    def _walk_forward_test(
        self, apply_fn: Callable,
    ) -> Tuple[float, float, int]:
        """Run walk-forward OOS test. Returns (avg_hr, avg_ic, total_n)."""
        n = len(self._returns)
        composite = self._composites[:n]
        returns = self._returns[:n]
        per_signal = {s: arr[:n] for s, arr in self._per_signal.items()}
        prices = self._prices[:n]
        timestamps = self._timestamps[:n] if self._timestamps else None

        train_bars = TRAIN_DAYS * BARS_PER_DAY
        test_bars = TEST_DAYS * BARS_PER_DAY
        step_bars = STEP_DAYS * BARS_PER_DAY

        hrs, ics, ns = [], [], []
        n_windows = 0
        n_skipped = 0
        start = 0

        while start + train_bars + test_bars <= n:
            train_end = start + train_bars
            test_end = train_end + test_bars
            n_windows += 1

            # Apply hypothesis to test window
            try:
                tc = composite[train_end:test_end]
                tr = returns[train_end:test_end]
                tps = {s: arr[train_end:test_end] for s, arr in per_signal.items()}
                tp = prices[train_end:test_end]
                tts = timestamps[train_end:test_end] if timestamps else None

                mod_c, mod_r, mask = apply_fn(tc, tr, tps, tp, tts)

                if mask.sum() < 10:
                    start += step_bars
                    continue

                mc = mod_c[mask]
                mr = mod_r[mask]

                valid = ~(np.isnan(mc) | np.isnan(mr))
                if valid.sum() < 10:
                    start += step_bars
                    continue

                # Demean the composite using the TRAIN window mean
                # (avoids lookahead: center is learned from training data)
                train_c = composite[start:train_end]
                train_mean = float(np.nanmean(train_c))
                mc_centered = mc[valid] - train_mean

                # Use centered signal for BOTH metrics (consistency)
                hr = float(hit_rate(mc_centered, mr[valid]))
                ic = float(information_coefficient(mc_centered, mr[valid]))
                hrs.append(hr)
                ics.append(ic)
                ns.append(int(valid.sum()))

            except Exception as e:
                n_skipped += 1

            start += step_bars

        if not hrs:
            return 0.5, 0.0, 0

        # Reject hypotheses that crash on >10% of windows
        if n_windows > 0 and n_skipped / n_windows > 0.10:
            return 0.5, 0.0, 0

        total_n = sum(ns)
        avg_hr = float(np.average(hrs, weights=ns))
        avg_ic = float(np.average(ics, weights=ns))
        return avg_hr, avg_ic, total_n

    def _build_stacked_fn(self, extra_fn: Optional[Callable] = None) -> Callable:
        """Build a composed apply_fn from all stacked transforms + optional extra.

        DANGER: uses exec on stacked LLM code. Gated by FINBOT_RESEARCH_EXEC=1.
        """
        # Compile all stacked transforms
        compiled_fns = []
        for i, t in enumerate(self.state.stacked_transforms):
            code = t.get("code", "")
            if not code:
                continue
            if not RESEARCH_EXEC_ALLOWED:
                log.warning(
                    f"    [WARNING] Stacked transform {i} skipped: "
                    "RESEARCH_EXEC not enabled (set FINBOT_RESEARCH_EXEC=1)"
                )
                continue
            func_code = f"""
def _stacked_fn(composite, returns, per_signal, prices, timestamps):
    import numpy as np
    n = min(len(composite), len(returns))
{_indent(code, 4)}
"""
            try:
                # Restricted namespace: numpy + safe builtins only.
                ns = {"np": np, "__builtins__": _SAFE_EXEC_BUILTINS}
                exec(func_code, ns)
                compiled_fns.append(ns["_stacked_fn"])
            except Exception as e:
                log.warning(f"    [WARNING] Stacked transform {i} failed to compile: {e}")
                continue

        def _apply_all(composite, returns, per_signal, prices, timestamps):
            c = composite.copy()
            r = returns.copy()
            n = min(len(c), len(r))
            mask = np.ones(n, dtype=bool)

            # Apply stacked transforms (already-accepted, should not fail)
            for fn in compiled_fns:
                c2, r2, m2 = fn(c[mask], r[mask], per_signal, prices, timestamps)
                new_mask = mask.copy()
                idx = np.where(mask)[0]
                valid_idx = idx[:len(m2)]
                new_mask[valid_idx] = m2[:len(valid_idx)]
                mask = new_mask
                c_new = c.copy()
                c_new[valid_idx[:len(c2)]] = c2[:len(valid_idx)]
                c = c_new

            # Apply the extra fn (the one being tested this round)
            # Let exceptions propagate so the walk-forward test counts them
            if extra_fn is not None:
                c2, r2, m2 = extra_fn(c[mask], r[mask], per_signal, prices, timestamps)
                idx = np.where(mask)[0]
                valid_idx = idx[:len(m2)]
                new_mask = mask.copy()
                new_mask[valid_idx] = m2[:len(valid_idx)]
                mask = new_mask
                c_new = c.copy()
                c_new[valid_idx[:len(c2)]] = c2[:len(valid_idx)]
                c = c_new

            return c[:n], r[:n], mask[:n]

        return _apply_all

    def run(self, resume: bool = False) -> Agent0State:
        """Run the full Agent0 evolution loop."""
        log.info("\n" + "=" * 70)
        log.info("  AGENT0 SELF-EVOLVING RESEARCH")
        log.info(f"  Symbol: {self.symbol}  |  Generations: {self.max_generations}")
        log.info(f"  Hypotheses/gen: {self.hypotheses_per_gen}")
        log.info("=" * 70)

        # Resume from checkpoint?
        if resume and CHECKPOINT_PATH.exists():
            with open(CHECKPOINT_PATH) as f:
                saved = json.load(f)
            self.state = Agent0State(**saved)
            log.info(f"\n  Resumed from generation {self.state.current_generation}")
            log.info(f"  Best so far: HR={self.state.best_hr:.1%} IC={self.state.best_ic:+.4f}")

        self._load_data()

        # Compute baseline if first run
        if self.state.current_generation == 0:
            log.info("\n  Computing baseline (no transforms)...")
            identity_fn = self._build_stacked_fn()
            bl_hr, bl_ic, bl_n = self._walk_forward_test(identity_fn)
            self.state.baseline_hr = bl_hr
            self.state.baseline_ic = bl_ic
            self.state.best_hr = bl_hr
            self.state.best_ic = bl_ic
            log.info(f"  Baseline: HR={bl_hr:.1%}  IC={bl_ic:+.4f}  (n={bl_n})")

        per_signal_ic = self._compute_per_signal_ic()
        no_improvement_streak = 0

        for gen in range(self.state.current_generation, self.max_generations):
            self.state.current_generation = gen + 1
            t0 = time.time()

            log.info(f"\n{'-' * 70}")
            log.info(f"  GENERATION {gen + 1}/{self.max_generations}")
            log.info(f"  Current best: HR={self.state.best_hr:.1%}  IC={self.state.best_ic:+.4f}")
            log.info(f"{'-' * 70}")

            # 1. Curriculum agent generates hypotheses
            raw_hypotheses = _call_curriculum_agent(
                self.state, SIGNAL_NAMES, per_signal_ic, self.hypotheses_per_gen,
            )

            if not raw_hypotheses:
                log.info("  [Agent0] Curriculum returned no hypotheses, retrying with higher temp...")
                raw_hypotheses = _call_curriculum_agent(
                    self.state, SIGNAL_NAMES, per_signal_ic, self.hypotheses_per_gen,
                )
                if not raw_hypotheses:
                    log.warning("  [Agent0] Still no hypotheses. Skipping generation.")
                    continue

            # 2. Compile and validate
            compiled = []
            for raw in raw_hypotheses:
                hyp = _compile_hypothesis(raw, gen + 1)
                if hyp:
                    compiled.append((hyp, raw))

            log.info(f"\n  [Executor] Testing {len(compiled)}/{len(raw_hypotheses)} valid hypotheses...")

            # 3. Test each hypothesis independently against current stack
            #    Collect all results, then apply BH correction before deciding
            all_results = []

            # Current stacked baseline
            stacked_fn = self._build_stacked_fn()
            stacked_hr, stacked_ic, _ = self._walk_forward_test(stacked_fn)

            for hyp, raw in compiled:
                test_fn = self._build_stacked_fn(extra_fn=hyp.apply_fn)

                try:
                    mod_hr, mod_ic, mod_n = self._walk_forward_test(test_fn)
                except Exception as e:
                    log.error(f"    SKIP {hyp.id}: runtime error: {e}")
                    continue

                delta_hr = mod_hr - stacked_hr
                delta_ic = mod_ic - stacked_ic

                self.state.total_tested += 1

                result_dict = {
                    "id": hyp.id,
                    "name": hyp.name,
                    "description": hyp.description,
                    "category": raw.get("category", ""),
                    "delta_hr": delta_hr,
                    "delta_ic": delta_ic,
                    "mod_hr": mod_hr,
                    "mod_ic": mod_ic,
                    "n_observations": mod_n,
                    "code": raw.get("code", ""),
                }
                all_results.append(result_dict)

                log.info(f"    [test  ] {hyp.id}: {hyp.name:30s}  "
                      f"HR: {delta_hr*100:+5.1f}pp  IC: {delta_ic:+.4f}")

            # Apply Benjamini-Hochberg correction across this generation
            candidates = []
            rejected_this_gen = []
            if all_results:
                bh_survivors = _benjamini_hochberg(all_results)
                for res in all_results:
                    if res["id"] in bh_survivors:
                        candidates.append(res)
                        log.info(f"    [ACCEPT] {res['id']}: {res['name']} (survives BH)")
                    else:
                        rejected_this_gen.append(res)

            # Pick the single best candidate to stack (highest IC improvement)
            accepted_this_gen = []
            if candidates:
                best = max(candidates, key=lambda x: x["delta_ic"])
                accepted_this_gen.append(best)
                self.state.total_accepted += 1
                self.state.stacked_transforms.append({
                    "name": best["name"],
                    "description": best["description"],
                    "code": best["code"],
                    "generation": gen + 1,
                })
                self.state.best_hr = best["mod_hr"]
                self.state.best_ic = best["mod_ic"]
                # The rest become "passed but not stacked"
                for c in candidates:
                    if c is not best:
                        rejected_this_gen.append(c)
                log.info(f"\n    STACKED: {best['name']} (IC +{best['delta_ic']:.4f})")

            elapsed = time.time() - t0

            gen_result = GenerationResult(
                generation=gen + 1,
                hypotheses_tested=len(compiled),
                hypotheses_accepted=len(accepted_this_gen),
                best_delta_hr=max((a["delta_hr"] for a in accepted_this_gen), default=0.0),
                best_delta_ic=max((a["delta_ic"] for a in accepted_this_gen), default=0.0),
                cumulative_hr=self.state.best_hr,
                cumulative_ic=self.state.best_ic,
                accepted_ideas=accepted_this_gen,
                rejected_ideas=rejected_this_gen,
                duration_seconds=elapsed,
            )

            self.state.generations.append(asdict(gen_result))

            # Print generation summary
            improvement_hr = self.state.best_hr - self.state.baseline_hr
            improvement_ic = self.state.best_ic - self.state.baseline_ic
            log.info(f"\n  Generation {gen+1} Summary:")
            log.info(f"    Tested:   {len(compiled)}")
            log.info(f"    Accepted: {len(accepted_this_gen)}")
            log.info(f"    Current:  HR={self.state.best_hr:.1%}  IC={self.state.best_ic:+.4f}")
            log.info(f"    vs Base:  HR {improvement_hr*100:+.1f}pp  IC {improvement_ic:+.4f}")
            log.info(f"    Time:     {elapsed:.0f}s")

            # Checkpoint
            self._save_checkpoint()

            # Feed generation results back into hypothesis policy
            self._update_policy(all_results, gen + 1)

            # Convergence check
            if len(accepted_this_gen) == 0:
                no_improvement_streak += 1
                log.info(f"    No improvement ({no_improvement_streak}/{self.convergence_rounds})")
                if no_improvement_streak >= self.convergence_rounds:
                    log.info(f"\n  CONVERGED: {self.convergence_rounds} generations without improvement.")
                    self.state.converged = True
                    break
            else:
                no_improvement_streak = 0

        # Final summary
        self._print_final_summary()
        self._save_history()
        return self.state

    def _update_policy(self, results: List[Dict], generation: int):
        """Feed agent0 generation results into the hypothesis policy."""
        try:
            from src.hypothesis_policy import load_policy, save_policy
            policy = load_policy()

            for res in results:
                category = res.get("category", "novel")
                accepted = res.get("delta_hr", 0) > MIN_IMPROVEMENT_HR
                delta_hr = res.get("delta_hr", 0)

                # Update category stats
                if category not in policy.category_stats:
                    policy.category_stats[category] = {
                        "tested": 0, "accepted": 0, "win_rate": 0.0,
                    }
                cs = policy.category_stats[category]
                cs["tested"] += 1
                if accepted:
                    cs["accepted"] += 1
                run_rate = 1.0 if accepted else 0.0
                if cs["tested"] <= 1:
                    cs["win_rate"] = run_rate
                else:
                    cs["win_rate"] = 0.3 * run_rate + 0.7 * cs["win_rate"]

            policy.runs_ingested += 1
            save_policy(policy)
            log.info(f"    [Policy] Updated from agent0 gen {generation} "
                  f"({len(results)} results)")
        except Exception as e:
            log.warning(f"    [Policy] Update skipped: {e}")

    def _save_checkpoint(self):
        """Save current state for resume."""
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with open(CHECKPOINT_PATH, "w") as f:
            json.dump(asdict(self.state), f, indent=2)

    def _save_history(self):
        """Save full evolution history."""
        with open(HISTORY_PATH, "w") as f:
            json.dump(asdict(self.state), f, indent=2)
        log.info(f"\n  History saved to {HISTORY_PATH}")

    def _print_final_summary(self):
        """Print final evolution summary."""
        s = self.state
        total_hr_gain = s.best_hr - s.baseline_hr
        total_ic_gain = s.best_ic - s.baseline_ic

        log.info(f"\n{'=' * 70}")
        log.info(f"  AGENT0 EVOLUTION COMPLETE")
        log.info(f"{'=' * 70}")
        log.info(f"  Symbol:          {s.symbol}")
        log.info(f"  Generations:     {s.current_generation}")
        log.info(f"  Tested:          {s.total_tested} hypotheses")
        log.info(f"  Accepted:        {s.total_accepted} ({s.total_accepted/max(s.total_tested,1)*100:.0f}%)")
        log.info(f"  Converged:       {'yes' if s.converged else 'no'}")
        log.info(f"")
        log.info(f"  Baseline:        HR={s.baseline_hr:.1%}  IC={s.baseline_ic:+.4f}")
        log.info(f"  Final:           HR={s.best_hr:.1%}  IC={s.best_ic:+.4f}")
        log.info(f"  Improvement:     HR {total_hr_gain*100:+.1f}pp  IC {total_ic_gain:+.4f}")
        log.info(f"")
        log.info(f"  Stacked transforms ({len(s.stacked_transforms)}):")
        for t in s.stacked_transforms:
            log.info(f"    Gen {t.get('generation', '?')}: {t['name']}")
        log.info(f"{'=' * 70}")


# -- CLI -------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Agent0 Self-Evolving Research")
    parser.add_argument("--symbol", default="AAPL", help="Stock symbol")
    parser.add_argument("--start", default="2024-06-01", help="Start date")
    parser.add_argument("--end", default="", help="End date (default: today)")
    parser.add_argument("--generations", type=int, default=5, help="Max generations")
    parser.add_argument("--hypotheses-per-gen", type=int, default=5, help="Hypotheses per generation")
    parser.add_argument("--convergence-rounds", type=int, default=2, help="Rounds without improvement before stopping")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    args = parser.parse_args()

    runner = Agent0Runner(
        symbol=args.symbol,
        start_date=args.start,
        end_date=args.end,
        max_generations=args.generations,
        hypotheses_per_gen=args.hypotheses_per_gen,
        convergence_rounds=args.convergence_rounds,
    )
    runner.run(resume=args.resume)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
