"""Pure, deterministic core for one-tap scan-preset buttons.

This module is I/O-free by construction: immutable data models and pure
decision functions only. All Discord/side effects live in the caller
(scan_preset_interaction.py, the thin I/O layer + orchestrator).

Import-boundary rule: this module may only import stdlib dataclasses/typing
and the preset catalog. No discord, no network, no logging of side effects.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# Curated, verified preset ids (subset of scanner.SCAN_MAP). Capped well under
# Discord's 5-per-row / 25-total limit; one button per row slot.
PRESET_ROWS: tuple[tuple[tuple[str, str], ...], ...] = (
    (
        ("sc_breakout", "sc_breakout"),
        ("volume_surge", "volume_surge"),
        ("short_squeeze", "short_squeeze"),
        ("macro_watchlist", "macro_watchlist"),
        ("oversold", "oversold"),
    ),
    (
        ("coiling", "coiling"),
        ("momentum", "momentum"),
        ("golden_cross", "golden_cross"),
        ("gap_up", "gap_up"),
        ("big_movers_up", "big_movers_up"),
    ),
)


@dataclass(frozen=True)
class ScanPress:
    """Immutable, validated scan-preset button press."""

    preset: str
    owner_uid: int

    def custom_id(self) -> str:
        return f"scan:{self.preset}:{self.owner_uid}"

    @classmethod
    def parse(cls, custom_id: str | None) -> ScanPress | None:
        """Parse a ``scan:<preset>:<uid>`` custom id, or None if malformed."""
        parts = (custom_id or "").strip().split(":")
        if len(parts) != 3 or parts[0] != "scan":
            return None
        try:
            return cls(preset=parts[1], owner_uid=int(parts[2]))
        except (TypeError, ValueError):
            return None


class PressVerdict(Enum):
    """Pure outcome of authorizing a scan button press."""

    GO = "go"
    LOCKED = "locked"  # clicked by someone other than the owner
    NOT_ALLOWED = "not_allowed"  # clicked user not on allowlist
    # UI only; the orchestrator owns conveying it to the user.


def decide_press(
    press: ScanPress,
    clicker: int,
    *,
    allow: set[int] | frozenset[int] | None,
    owners: set[int] | frozenset[int] | None,
) -> PressVerdict:
    """Pure authorization: decide if a button press may run a scan.

    Deterministic given (press, clicker, allow, owners). No I/O, no mutable
    state, no exceptions. Contract: returns a verdict for every input.
    """
    if clicker != press.owner_uid:
        return PressVerdict.LOCKED
    allow = set(allow or frozenset())
    owners = set(owners or frozenset())
    if allow and clicker not in allow and clicker not in owners:
        return PressVerdict.NOT_ALLOWED
    return PressVerdict.GO


def count_preset_buttons() -> int:
    """Total button count for the curated rows (adapter may cap at 25)."""
    return sum(len(row) for row in PRESET_ROWS)


def validate_row_limits() -> bool:
    """Invariant: rows are within Discord's 5-per-row / 25-total cap."""
    return (
        len(PRESET_ROWS) <= 5
        and all(len(row) <= 5 for row in PRESET_ROWS)
        and count_preset_buttons() <= 25
    )


def prompt_for_preset(press: ScanPress) -> str:
    """Pure: the agent re-run prompt for a preset (no f-string drift in I/O)."""
    return f"run_scan {press.preset}"
