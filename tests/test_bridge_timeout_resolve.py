"""Torture chamber for the Discord gateway timeout-resolution pure function."""

from __future__ import annotations

import random

from src.gateway.discord_bridge import DiscordGatewayBridge


class _Pre:
    def __init__(self, agent_text: str = "", **kw):
        self.agent_text = agent_text
        self.user_id = kw.get("user_id", 1)
        self.is_owner = kw.get("is_owner", False)
        self.display_name = kw.get("display_name", "x")
        self.consumed = False
        self.stage = "ok"


def _bridge(config: dict) -> DiscordGatewayBridge:
    # __init__ builds an InboundPipeline; avoid heavy init by constructing
    # via __new__ and stubbing pipeline/config (method under test only reads
    # self.config).
    b = object.__new__(DiscordGatewayBridge)
    b.config = dict(config)
    b.pipeline = None
    b.bot = None
    return b


def _no_message():
    return None


def test_pinned_wall_wins_and_clamps_low():
    b = _bridge({"turn_timeout_s": 30})  # below 90s floor
    wall, warn = b._resolve_turn_timeout(_Pre("pro"), _no_message())
    assert wall == 90.0  # clamped to floor
    assert warn == max(30.0, wall * 0.75)  # 67.5


def test_pinned_wall_clamps_high():
    b = _bridge({"turn_timeout": 900})  # above 600s cap
    wall, _ = b._resolve_turn_timeout(_Pre(), _no_message())
    assert wall == 600.0


def test_default_floor_no_pin():
    b = _bridge({})  # no pin -> intent-derived; default 300
    wall, warn = b._resolve_turn_timeout(_Pre("chart NVDA"), _no_message())
    assert 90.0 <= wall <= 600.0
    assert warn <= wall


def test_warn_disabled_when_frac_zero():
    b = _bridge({"turn_timeout_warn_frac": 0})
    wall, warn = b._resolve_turn_timeout(_Pre(), _no_message())
    assert warn == 0.0


def test_warn_never_below_floor_when_enabled():
    # warn_s floored at 30s regardless of wall.
    b = _bridge({"turn_timeout_s": 91, "turn_timeout_warn_frac": 0.1})
    wall, warn = b._resolve_turn_timeout(_Pre(), _no_message())
    assert warn == max(30.0, wall * 0.1)


def test_pure_deterministic_across_samples():
    rng = random.Random(11)
    for _ in range(300):
        cfg = {"turn_timeout_s": rng.choice([None, rng.randint(1, 1200)])}
        if rng.random() < 0.3:
            cfg["turn_timeout_warn_frac"] = rng.choice([0, 0.1, 0.5, 0.75, 1.0])
        b = _bridge(cfg)
        a = b._resolve_turn_timeout(_Pre("momentum scan"), _no_message())
        bb = b._resolve_turn_timeout(_Pre("momentum scan"), _no_message())
        assert a == bb
        wall, warn = a
        assert 90.0 <= wall <= 600.0
        assert warn == 0.0 or 30.0 <= warn <= wall
