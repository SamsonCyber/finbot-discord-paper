"""Scan-preset one-tap buttons: pure-core properties + torture cases.

Pure core (scan_preset_logic) is determinism-tested across adversarial inputs
(the Antithesis-style torture chamber for this increment); the interaction
layer is thin, so only adapter shape + detection are covered here.
"""

from __future__ import annotations

import random

from src.agent.scan_preset_logic import (
    PRESET_ROWS,
    PressVerdict,
    ScanPress,
    count_preset_buttons,
    decide_press,
    prompt_for_preset,
    validate_row_limits,
)
from src.gateway.discord_bridge import _is_scan_presets_reply

OWNER = 705920450428928067
OTHER = 123456789012345678


# ── immutable model ────────────────────────────────────────────────────────
def test_custom_id_roundtrip():
    press = ScanPress("sc_breakout", OWNER)
    assert ScanPress.parse(press.custom_id()) == press


def test_parse_malformed_is_none():
    for bad in ("fu:chart:1", "scan:foo:notanint", "scan:foo:", "x:y:z", "", "scan"):
        assert ScanPress.parse(bad) is None, bad


def test_scanpress_is_frozen():
    p = ScanPress("coiling", OWNER)
    try:
        p.preset = "other"  # type: ignore[misc]
    except Exception:
        pass
    else:
        raise AssertionError("ScanPress must be immutable")


# ── pure decision matrix ───────────────────────────────────────────────────
def test_decide_owner_only():
    assert decide_press(ScanPress("x", OWNER), OWNER, allow=set(), owners=set()) == PressVerdict.GO
    # Mismatched clicker is always LOCKED regardless of allowlist
    assert (
        decide_press(ScanPress("x", OWNER), OTHER, allow={OTHER}, owners={OTHER})
        == PressVerdict.LOCKED
    )


def test_decide_allowlist_enforcement():
    allow = {OWNER, 999}
    assert decide_press(ScanPress("x", OWNER), OWNER, allow=allow, owners=set()) == PressVerdict.GO
    # A non-owner clicker is LOCKED before allowlist is even consulted.
    assert (
        decide_press(ScanPress("x", OWNER), 777, allow=allow, owners=set())
        == PressVerdict.LOCKED
    )
    # Owner-mismatch check passes only when clicker == owner; a foreign owner
    # id not in the allowlist yields NOT_ALLOWED.
    foreign = 55555
    assert (
        decide_press(ScanPress("x", foreign), foreign, allow=allow, owners=set())
        == PressVerdict.NOT_ALLOWED
    )


def test_decide_owner_shortcircuit():
    # Owners bypass the allowlist check.
    assert (
        decide_press(ScanPress("x", OWNER), OWNER, allow=set(), owners={OWNER, 555})
        == PressVerdict.GO
    )


def test_decide_none_allowlist_allows_any_non_owner_but_locks_owner_mismatch():
    # allow=None (downstream treats as "no allowlist") -> owner click is GO.
    assert decide_press(ScanPress("x", OWNER), OWNER, allow=None, owners=None) == PressVerdict.GO
    assert (
        decide_press(ScanPress("x", OWNER), OTHER, allow=None, owners=None)
        == PressVerdict.LOCKED
    )


def test_decide_is_pure_deterministic():
    rng = random.Random(7)
    allow = {OWNER, 1, 2, 3}
    owners = {OWNER}
    for _ in range(200):
        press_owner = rng.choice([OWNER, OTHER])
        clicker = rng.choice([OWNER, OTHER, 1, 2, 3, 999])
        a = decide_press(ScanPress("p", press_owner), clicker, allow=allow, owners=owners)
        b = decide_press(ScanPress("p", press_owner), clicker, allow=allow, owners=owners)
        assert a == b  # no internal state, no nondeterminism


# ── preset catalog invariants ──────────────────────────────────────────────
def test_preset_rows_within_discord_limits():
    assert validate_row_limits()
    assert len(PRESET_ROWS) <= 5
    for row in PRESET_ROWS:
        assert len(row) <= 5
    assert count_preset_buttons() <= 25


def test_preset_rows_are_real_presets():
    from src.scanner import get_preset_meta

    meta = get_preset_meta() or {}
    for row in PRESET_ROWS:
        for preset, _label in row:
            assert preset in meta, f"{preset} not a real preset id"


def test_prompt_is_scoped_to_preset():
    assert prompt_for_preset(ScanPress("short_squeeze", OWNER)) == "run_scan short_squeeze"


def test_view_builds_expected_button_count():
    from src.agent.scan_preset_interaction import _presets_view

    view = _presets_view(OWNER)
    assert len(view.children) == count_preset_buttons()
    for btn in view.children:
        assert btn.custom_id.startswith("scan:")
        assert str(OWNER) in btn.custom_id


def test_detection_positive_and_negative():
    listing = (
        "**Scan presets I have (live, 33 total)**\n\nVolume / Flow (5)\n"
        "- volume_surge"
    )
    assert _is_scan_presets_reply(listing)
    assert _is_scan_presets_reply("Hit me with a preset name")
    assert not _is_scan_presets_reply("RDW tape analysis")
    assert not _is_scan_presets_reply("")
