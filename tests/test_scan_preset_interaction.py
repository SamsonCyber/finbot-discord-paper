"""Scan-preset one-tap buttons: custom_id round-trip, view shape, detection."""

from __future__ import annotations

from src.agent.scan_preset_interaction import (
    _PRESET_ROWS,
    _parse_scan_preset_id,
    _presets_view,
    make_scan_preset_id,
)
from src.gateway.discord_bridge import _is_scan_presets_reply

OWNER = 705920450428928067


def test_custom_id_roundtrip():
    cid = make_scan_preset_id("sc_breakout", OWNER)
    assert _parse_scan_preset_id(cid) == ("sc_breakout", OWNER)


def test_custom_id_no_alias_gibberish():
    assert _parse_scan_preset_id("scan:foo:notanint") is None
    assert _parse_scan_preset_id("fu:chart:1") is None


def test_preset_rows_within_discord_limits():
    # Discord caps: 5 buttons/row, 25 total. We use 2 clean rows.
    assert len(_PRESET_ROWS) <= 5
    for row in _PRESET_ROWS:
        assert len(row) <= 5
    total = sum(len(r) for r in _PRESET_ROWS)
    assert total <= 25


def test_preset_rows_are_real_presets():
    from src.scanner import get_preset_meta

    meta = get_preset_meta() or {}
    for row in _PRESET_ROWS:
        for preset, _label in row:
            assert preset in meta, f"{preset} not a real preset id"


def test_view_builds_expected_button_count():
    view = _presets_view(OWNER)
    assert len(view.children) == sum(len(r) for r in _PRESET_ROWS)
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
