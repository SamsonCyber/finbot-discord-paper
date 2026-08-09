"""Prove cleanup consolidations: single config source + dead modules gone + live alerts path."""

from __future__ import annotations

import importlib
import json
import sys

import pytest


def test_agent_config_reexports_discord_config():
    """src.agent.config must share identity with src.discord.config (single source)."""
    from src.agent import config as acfg
    from src.discord import config as dcfg

    assert acfg.DM_CHAT_CONFIG is dcfg.DM_CHAT_CONFIG
    assert acfg.DM_CHAT_CONFIG.get("timeout") is None
    assert acfg.DM_CHAT_CONFIG.get("turn_timeout_s") is None
    assert acfg.AGENTIC_ONLY is dcfg.AGENTIC_ONLY
    assert acfg.CHART_SERVICE_TIMEOUT == dcfg.CHART_SERVICE_TIMEOUT
    assert acfg.PRICE_ALERTS_FILE == dcfg.PRICE_ALERTS_FILE


def test_dead_duplicate_modules_not_importable():
    """Removed unwired duplicates must not be importable."""
    dead = (
        "src.alerts.price_alerts",
        "src.feeds.price_alerts",
        "src.alerts.delivery",
        "src.alerts.signal_monitor",
    )
    for name in dead:
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(name)
        # Drop any partial load so a later import of a sibling package is clean
        sys.modules.pop(name, None)


def test_live_price_alerts_path_via_discord_utils(tmp_path, monkeypatch):
    """Discord price alerts still load/save through the live utils helpers."""
    from src.discord import utils as du

    alerts_file = tmp_path / "discord_price_alerts.json"
    monkeypatch.setattr(du, "PRICE_ALERTS_FILE", alerts_file)
    payload = {"NVDA": [{"user_id": 1, "price": 180.0, "condition": "above"}]}
    du.save_price_alerts(payload)
    loaded = du.load_price_alerts()
    assert loaded == payload
    assert json.loads(alerts_file.read_text(encoding="utf-8")) == payload


def test_gateway_delivery_is_the_live_delivery_module():
    """Chunk helpers ship from gateway.delivery (alerts.delivery removed)."""
    from src.gateway.delivery import DISCORD_MSG_LIMIT, chunk_text

    chunks = chunk_text("a" * 2500, limit=1900)
    assert len(chunks) >= 2
    assert all(len(c) <= 1900 for c in chunks)
    assert DISCORD_MSG_LIMIT >= 1900


def test_resolve_or_prefer_is_single_secret_path_helper(tmp_path, monkeypatch):
    """Secret basenames resolve through secrets_paths.resolve_or_prefer only."""
    from src.agent import secrets_paths as sp

    secrets_root = tmp_path / "secrets"
    secrets_root.mkdir()
    pin = secrets_root / "finbot_dm_pin.txt"
    pin.write_text("x", encoding="utf-8")
    monkeypatch.setenv("FINBOT_SECRETS_DIR", str(secrets_root))
    # Drop caches that may have resolved before env was set
    found = sp.resolve_or_prefer("finbot_dm_pin.txt")
    assert found == pin
    # Prefer path when missing: still under secrets dir, same basename
    missing = sp.resolve_or_prefer("not_a_real_secret_xyz.txt")
    assert missing.name == "not_a_real_secret_xyz.txt"
    assert secrets_root in missing.parents or missing.parent == secrets_root


def test_utils_json_helpers_share_load_save(tmp_path, monkeypatch):
    """Subs/prefs/alerts all go through the shared json helpers (no fork)."""
    from src.discord import utils as du

    monkeypatch.setattr(du, "SUBS_FILE", tmp_path / "subs.json")
    monkeypatch.setattr(du, "PREFS_FILE", tmp_path / "prefs.json")
    monkeypatch.setattr(du, "PRICE_ALERTS_FILE", tmp_path / "alerts.json")

    du.save_subs({"SPY": [1]})
    du.save_prefs({"1": {"tier": "pro"}})
    du.save_price_alerts({"1": [{"symbol": "AAPL", "target": 200.0}]})

    assert du.load_subs() == {"SPY": [1]}
    assert du.load_prefs() == {"1": {"tier": "pro"}}
    assert du.load_price_alerts() == {"1": [{"symbol": "AAPL", "target": 200.0}]}


def test_bootstrap_dm_gate_shared_by_pipeline_and_dm_chat():
    """bootstrap_dm_gate returns allowlist + owners + security for DM config."""
    from src.agent.allowlist import bootstrap_dm_gate

    allowlist, owners, security = bootstrap_dm_gate(
        {"allowed_user_ids": [42], "owner_ids": [99], "pin_enabled": False}
    )
    assert 42 in allowlist
    assert 99 in owners
    assert 99 in allowlist
    assert security is not None


def test_discord_entry_exports_main():
    """Public launch surface: src.discord.main is callable."""
    from src.discord import main

    assert callable(main)
