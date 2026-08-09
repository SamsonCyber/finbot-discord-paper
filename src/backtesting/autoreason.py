"""
AutoReason — Iterative refinement for subjective domains.

AutoResearch works because val_bpb gives an objective fitness function.
AutoReason constructs a subjective one through independent blind evaluation,
the same way science uses peer review where math uses proofs.

The protocol:
1. Generate version A from the task description.
2. A fresh agent (strawman critic) attacks A with no drafting context.
3. A separate author sees only [task, A, critique] and produces version B.
4. A third agent (editorial merge) sees only [task, A, B] and synthesizes AB.
5. A blind judge panel with randomized labels picks the strongest of A, B, AB.
6. The winner becomes the new A and the loop repeats.
7. Convergence: judges consistently pick the incumbent.

Every role runs in a fresh context window with no shared history.
This decorrelates the biases that make standard LLM self-improvement degenerate.

Usage:
    from src.backtesting.autoreason import AutoReasonLoop

    loop = AutoReasonLoop(
        task="Write a trading thesis for NVDA given current market conditions.",
        context={"price": 950, "sector": "semis", "vix": 18},
    )
    result = loop.run(on_progress=lambda r, msg: print(f"[Round {r}] {msg}"))
    print(result.final_version)
"""

import json
import random
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field, asdict

log = logging.getLogger(__name__)


# ── Result Dataclasses ─────────────────────────────────────────────

@dataclass
class JudgeVote:
    """One judge's evaluation."""
    judge_id: int
    chosen_label: str       # randomized label the judge picked
    chosen_version: str     # "A", "B", or "AB" (de-randomized)
    consistent: bool        # same pick across label-swap
    reasoning: str


@dataclass
class RoundResult:
    """Results from one refinement round."""
    round_num: int
    critic_summary: str
    versions_produced: List[str]   # ["A", "B", "AB"]
    votes: List[JudgeVote]
    winner: str                    # "A", "B", or "AB"
    vote_counts: Dict[str, int]    # {"A": 2, "B": 0, "AB": 3}
    agreement_rate: float          # fraction of consistent judges
    incumbent_survived: bool       # did A win?
    duration_seconds: float


@dataclass
class AutoReasonResult:
    """Complete autoreason run results."""
    task: str
    rounds: List[RoundResult]
    final_version: str             # the winning text
    total_rounds: int
    converged: bool
    convergence_reason: str        # "incumbent_survived", "max_rounds", "llm_unavailable"
    consecutive_incumbent_wins: int
    total_llm_calls: int
    total_duration_seconds: float
    completed_at: str


# ── System Prompts (each role is fully isolated) ───────────────────

SYSTEM_DRAFTER = """You produce high-quality written output for the given task.
Write the best version you can. Be specific, concrete, and substantive.
Output ONLY the content itself — no meta-commentary, no "here is my version", no preamble."""

SYSTEM_CRITIC = """You are a rigorous critic performing a blind review.
You have never seen the drafting process — only the finished output.
Your job: find the single most important weakness and articulate precisely
why it fails and what a stronger version would do differently.

Be specific. Name the exact sentence, claim, or structural choice that's weak.
Don't list every flaw — identify THE one that matters most and go deep on it.
Output ONLY your critique — no preamble, no "Overall this is good but..."."""

SYSTEM_REVISION_AUTHOR = """You are an author producing a revised version.
You will receive:
1. The original task description
2. Version A (the current best)
3. A critique of Version A

Produce Version B that addresses the critique while preserving what works in A.
You may restructure, rewrite, or take a different approach entirely.
Output ONLY the new version — no meta-commentary about what you changed."""

SYSTEM_EDITORIAL_MERGE = """You are an editor producing a final synthesis.
You will receive:
1. The original task description
2. Two versions (Version 1 and Version 2)

You may:
- Adopt either version wholesale
- Take specific sections from each
- Restructure using the strongest elements of both

Your goal is the strongest possible output for the task. Not a compromise — a selection.
Output ONLY the merged version — no explanation of your editorial choices."""

SYSTEM_JUDGE = """You are a blind evaluator. You will see a task description and
multiple candidate versions labeled with random letters.

Pick the single strongest version. Evaluate on:
- Correctness and specificity of claims
- Structural clarity
- Whether it accomplishes the task's actual goal
- Absence of hedging, filler, or vague language

Output ONLY valid JSON:
{"pick": "<label>", "reasoning": "<one sentence explaining why>"}

Do not mention the other versions. Do not hedge. Pick one."""


# ── Core Loop ──────────────────────────────────────────────────────

class AutoReasonLoop:
    """
    Iterative blind-evaluation refinement loop for subjective domains.

    Each role (drafter, critic, author, merger, judge) runs in a fresh
    LLM context with no shared history. Label randomization and swap-
    consistency checks eliminate position bias.
    """

    OUTPUT_DIR = Path("data/autoreason")

    def __init__(
        self,
        task: str,
        context: Optional[Dict[str, Any]] = None,
        max_rounds: int = 8,
        judge_panel_size: int = 5,
        convergence_threshold: int = 2,  # incumbent wins N consecutive rounds -> stop
        model: Optional[str] = None,
        temperature: float = 0.4,
        max_tokens: int = 2048,
    ):
        self.task = task
        self.context = context or {}
        self.max_rounds = max_rounds
        self.judge_panel_size = judge_panel_size
        self.convergence_threshold = convergence_threshold
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._llm_calls = 0

        self.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    def _get_client(self):
        """Get a fresh LLM client (respects existing singleton + circuit breaker)."""
        from src.agents.llm_client import get_llm_client
        return get_llm_client()

    def _call_llm(self, system: str, user: str) -> Optional[str]:
        """Single isolated LLM call. Returns text or None."""
        client = self._get_client()
        if not client.available:
            return None
        self._llm_calls += 1
        return client.chat(
            system_prompt=system,
            user_prompt=user,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

    def _call_llm_json(self, system: str, user: str) -> Optional[Dict]:
        """Single isolated LLM call expecting JSON."""
        client = self._get_client()
        if not client.available:
            return None
        self._llm_calls += 1
        return client.chat_json(
            system_prompt=system,
            user_prompt=user,
            temperature=self.temperature,
            max_tokens=256,
            default=None,
        )

    def _format_task(self) -> str:
        """Format the task + optional context into a user prompt."""
        parts = [f"TASK:\n{self.task}"]
        if self.context:
            ctx_str = "\n".join(f"  {k}: {v}" for k, v in self.context.items())
            parts.append(f"\nCONTEXT:\n{ctx_str}")
        return "\n".join(parts)

    # ── Individual Roles ───────────────────────────────────────────

    def _generate_initial(self) -> Optional[str]:
        """Role: initial drafter. Fresh context, sees only the task."""
        return self._call_llm(SYSTEM_DRAFTER, self._format_task())

    def _critique(self, version_a: str) -> Optional[str]:
        """Role: strawman critic. Fresh context, sees only the output."""
        prompt = (
            f"{self._format_task()}\n\n"
            f"VERSION TO REVIEW:\n{version_a}"
        )
        return self._call_llm(SYSTEM_CRITIC, prompt)

    def _revise(self, version_a: str, critique: str) -> Optional[str]:
        """Role: revision author. Sees task + A + critique. No other history."""
        prompt = (
            f"{self._format_task()}\n\n"
            f"VERSION A:\n{version_a}\n\n"
            f"CRITIQUE OF VERSION A:\n{critique}"
        )
        return self._call_llm(SYSTEM_REVISION_AUTHOR, prompt)

    def _merge(self, version_a: str, version_b: str) -> Optional[str]:
        """Role: editorial merge. Sees task + two versions. No drafting history."""
        # Randomize which version appears first to avoid position bias
        if random.random() < 0.5:
            v1, v2 = version_a, version_b
        else:
            v1, v2 = version_b, version_a
        prompt = (
            f"{self._format_task()}\n\n"
            f"VERSION 1:\n{v1}\n\n"
            f"VERSION 2:\n{v2}"
        )
        return self._call_llm(SYSTEM_EDITORIAL_MERGE, prompt)

    def _judge_once(self, candidates: Dict[str, str]) -> Optional[Dict]:
        """
        One judge evaluation with randomized labels.
        Returns {"pick": label, "reasoning": str} or None.
        """
        # Assign random single-letter labels
        labels = random.sample("XYZWVUTRQPNMLJKHGFDCBA", len(candidates))
        label_map = {}  # label -> version_key ("A", "B", "AB")
        labeled_text = []

        for label, (version_key, text) in zip(labels, candidates.items()):
            label_map[label] = version_key
            labeled_text.append(f"VERSION {label}:\n{text}")

        prompt = (
            f"{self._format_task()}\n\n"
            + "\n\n".join(labeled_text)
        )

        result = self._call_llm_json(SYSTEM_JUDGE, prompt)
        if not result or "pick" not in result:
            return None

        picked_label = str(result["pick"]).strip().upper()
        if picked_label not in label_map:
            return None

        return {
            "label": picked_label,
            "version_key": label_map[picked_label],
            "reasoning": str(result.get("reasoning", "")),
            "label_map": label_map,
        }

    def _judge_with_swap(self, candidates: Dict[str, str], judge_id: int) -> Optional[JudgeVote]:
        """
        Run one judge twice with different label assignments.
        Only count the vote if both runs agree on the same version.
        """
        result1 = self._judge_once(candidates)
        result2 = self._judge_once(candidates)

        if result1 is None or result2 is None:
            return None

        consistent = result1["version_key"] == result2["version_key"]

        return JudgeVote(
            judge_id=judge_id,
            chosen_label=result1["label"],
            chosen_version=result1["version_key"] if consistent else result1["version_key"],
            consistent=consistent,
            reasoning=result1["reasoning"],
        )

    def _run_judge_panel(self, candidates: Dict[str, str]) -> List[JudgeVote]:
        """Run the full judge panel with swap-consistency checks."""
        votes = []
        for j in range(self.judge_panel_size):
            vote = self._judge_with_swap(candidates, judge_id=j)
            if vote is not None:
                votes.append(vote)
        return votes

    def _tally_votes(self, votes: List[JudgeVote]) -> Dict[str, int]:
        """Count votes, only counting consistent judges."""
        counts: Dict[str, int] = {}
        for v in votes:
            if v.consistent:
                counts[v.chosen_version] = counts.get(v.chosen_version, 0) + 1
        return counts

    # ── Checkpoint / Resume ────────────────────────────────────────

    def _checkpoint_path(self) -> Path:
        task_hash = hash(self.task) % 10**8
        return self.OUTPUT_DIR / f"checkpoint_{task_hash}.json"

    def _save_checkpoint(self, current_a: str, rounds: List[dict],
                         consecutive_wins: int, next_round: int):
        checkpoint = {
            "task": self.task,
            "context": self.context,
            "current_a": current_a,
            "rounds": rounds,
            "consecutive_wins": consecutive_wins,
            "next_round": next_round,
        }
        with open(self._checkpoint_path(), 'w') as f:
            json.dump(checkpoint, f, indent=2)

    def _load_checkpoint(self) -> Optional[Dict]:
        cp = self._checkpoint_path()
        if cp.exists():
            try:
                with open(cp, 'r') as f:
                    data = json.load(f)
                # Only resume if same task
                if data.get("task") == self.task:
                    return data
            except Exception:
                pass
        return None

    def _clear_checkpoint(self):
        cp = self._checkpoint_path()
        if cp.exists():
            cp.unlink()

    # ── Main Loop ──────────────────────────────────────────────────

    def run(
        self,
        on_progress: Optional[Callable[[int, str], None]] = None,
    ) -> AutoReasonResult:
        """
        Execute the autoreason loop.

        Args:
            on_progress: callback(round_num, message) for status updates.

        Returns:
            AutoReasonResult with the final refined version and full audit trail.
        """
        t_start = time.time()
        rounds: List[RoundResult] = []
        consecutive_incumbent_wins = 0
        start_round = 0

        # Resume from checkpoint if available
        checkpoint = self._load_checkpoint()
        if checkpoint:
            current_a = checkpoint["current_a"]
            rounds_data = checkpoint["rounds"]
            consecutive_incumbent_wins = checkpoint["consecutive_wins"]
            start_round = checkpoint["next_round"]
            if on_progress:
                on_progress(start_round, f"Resuming from checkpoint at round {start_round + 1}")
        else:
            # Step 0: Generate initial version
            if on_progress:
                on_progress(0, "Generating initial version...")

            current_a = self._generate_initial()
            if current_a is None:
                return AutoReasonResult(
                    task=self.task, rounds=[], final_version="",
                    total_rounds=0, converged=False,
                    convergence_reason="llm_unavailable",
                    consecutive_incumbent_wins=0,
                    total_llm_calls=self._llm_calls,
                    total_duration_seconds=time.time() - t_start,
                    completed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                )

        convergence_reason = "max_rounds"

        for round_num in range(start_round, self.max_rounds):
            t_round = time.time()

            # ── Step 1: Strawman critique ──
            if on_progress:
                on_progress(round_num, f"Round {round_num + 1}/{self.max_rounds}: critic attacking...")

            critique = self._critique(current_a)
            if critique is None:
                convergence_reason = "llm_unavailable"
                break

            # ── Step 2: Revision author produces B ──
            if on_progress:
                on_progress(round_num, f"Round {round_num + 1}/{self.max_rounds}: author revising...")

            version_b = self._revise(current_a, critique)
            if version_b is None:
                convergence_reason = "llm_unavailable"
                break

            # ── Step 3: Editorial merge produces AB ──
            if on_progress:
                on_progress(round_num, f"Round {round_num + 1}/{self.max_rounds}: editor merging...")

            version_ab = self._merge(current_a, version_b)
            if version_ab is None:
                convergence_reason = "llm_unavailable"
                break

            # ── Step 4: Blind judge panel ──
            if on_progress:
                on_progress(round_num, f"Round {round_num + 1}/{self.max_rounds}: judges evaluating ({self.judge_panel_size} judges, swap-checked)...")

            candidates = {"A": current_a, "B": version_b, "AB": version_ab}
            votes = self._run_judge_panel(candidates)

            if not votes:
                convergence_reason = "llm_unavailable"
                break

            vote_counts = self._tally_votes(votes)
            consistent_votes = [v for v in votes if v.consistent]
            agreement_rate = len(consistent_votes) / len(votes) if votes else 0.0

            # Determine winner (majority of consistent votes)
            if vote_counts:
                winner = max(vote_counts, key=vote_counts.get)
            else:
                # No consistent votes — keep incumbent
                winner = "A"

            incumbent_survived = (winner == "A")

            round_result = RoundResult(
                round_num=round_num,
                critic_summary=critique[:500],
                versions_produced=["A", "B", "AB"],
                votes=votes,
                winner=winner,
                vote_counts=vote_counts,
                agreement_rate=agreement_rate,
                incumbent_survived=incumbent_survived,
                duration_seconds=time.time() - t_round,
            )
            rounds.append(round_result)

            if on_progress:
                counts_str = ", ".join(f"{k}={v}" for k, v in sorted(vote_counts.items()))
                on_progress(
                    round_num,
                    f"Round {round_num + 1} done: winner={winner} ({counts_str}), "
                    f"agreement={agreement_rate:.0%}"
                )

            # ── Step 5: Update incumbent ──
            if incumbent_survived:
                consecutive_incumbent_wins += 1
            else:
                consecutive_incumbent_wins = 0
                current_a = candidates[winner]

            # ── Step 6: Checkpoint ──
            serializable_rounds = []
            for r in rounds:
                rd = {
                    "round_num": r.round_num,
                    "critic_summary": r.critic_summary,
                    "winner": r.winner,
                    "vote_counts": r.vote_counts,
                    "agreement_rate": r.agreement_rate,
                    "incumbent_survived": r.incumbent_survived,
                    "duration_seconds": r.duration_seconds,
                    "votes": [
                        {"judge_id": v.judge_id, "chosen_version": v.chosen_version,
                         "consistent": v.consistent, "reasoning": v.reasoning}
                        for v in r.votes
                    ],
                }
                serializable_rounds.append(rd)

            self._save_checkpoint(
                current_a=current_a,
                rounds=serializable_rounds,
                consecutive_wins=consecutive_incumbent_wins,
                next_round=round_num + 1,
            )

            # ── Step 7: Check convergence ──
            if consecutive_incumbent_wins >= self.convergence_threshold:
                convergence_reason = "incumbent_survived"
                if on_progress:
                    on_progress(
                        round_num,
                        f"Converged: incumbent survived {consecutive_incumbent_wins} "
                        f"consecutive rounds."
                    )
                break

        # ── Save final result ──
        self._clear_checkpoint()

        result = AutoReasonResult(
            task=self.task,
            rounds=rounds,
            final_version=current_a,
            total_rounds=len(rounds),
            converged=(convergence_reason == "incumbent_survived"),
            convergence_reason=convergence_reason,
            consecutive_incumbent_wins=consecutive_incumbent_wins,
            total_llm_calls=self._llm_calls,
            total_duration_seconds=time.time() - t_start,
            completed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )

        # Persist
        output_file = self.OUTPUT_DIR / f"autoreason_{int(time.time())}.json"
        try:
            serializable = asdict(result)
            with open(output_file, 'w') as f:
                json.dump(serializable, f, indent=2)
            log.info("AutoReason result saved to %s", output_file)
        except Exception as e:
            log.warning("Failed to save autoreason result: %s", e)

        return result


# ── CLI Entry Point ────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="AutoReason: iterative blind-evaluation refinement"
    )
    parser.add_argument("task", help="The task to reason about (in quotes)")
    parser.add_argument("--context", type=str, default="{}",
                        help='JSON context dict, e.g. \'{"price": 950}\'')
    parser.add_argument("--max-rounds", type=int, default=8)
    parser.add_argument("--judges", type=int, default=5)
    parser.add_argument("--convergence", type=int, default=2,
                        help="Consecutive incumbent wins to stop")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--max-tokens", type=int, default=2048)
    args = parser.parse_args()

    context = json.loads(args.context)

    loop = AutoReasonLoop(
        task=args.task,
        context=context,
        max_rounds=args.max_rounds,
        judge_panel_size=args.judges,
        convergence_threshold=args.convergence,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    def progress(r, msg):
        print(f"  [{r+1}] {msg}")

    print(f"AutoReason: {args.task[:80]}...")
    print(f"  Judges: {args.judges}, Max rounds: {args.max_rounds}, "
          f"Convergence: {args.convergence} consecutive wins")
    print()

    result = loop.run(on_progress=progress)

    print()
    print(f"{'CONVERGED' if result.converged else 'DID NOT CONVERGE'} "
          f"after {result.total_rounds} rounds "
          f"({result.convergence_reason})")
    print(f"LLM calls: {result.total_llm_calls}, "
          f"Duration: {result.total_duration_seconds:.1f}s")
    print()
    print("=" * 60)
    print("FINAL VERSION:")
    print("=" * 60)
    print(result.final_version)


if __name__ == "__main__":
    main()
