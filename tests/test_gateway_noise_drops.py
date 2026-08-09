"""Quiet noise drops: bot/guild must not spam chat JSONL with bodies.

CT200 evidence (2026-07-31): FinancialJuice ~729 inbound; most chat_jsonl lines
were stage=bot drops with full news text. Ship path is InboundPipeline.precheck
+ discord_bridge bot inbound branch.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import pytest

from src.gateway.events import MessageEvent
from src.gateway.pipeline import InboundPipeline, is_noise_drop_stage


def _event(**kwargs) -> MessageEvent:
    base = dict(
        platform="discord",
        message_id="m1",
        user_id="123456789012345678",
        chat_id="c1",
        chat_type="dm",
        text="BREAKING: long feed body that must not hit JSONL",
        display_name="FinancialJuice",
        received_at=time.time(),
        is_bot=False,
        guild_id=None,
    )
    base.update(kwargs)
    return MessageEvent(**base)


@pytest.fixture
def pipe(monkeypatch):
    """Real InboundPipeline with identity/security stubbed (no secrets / Discord)."""
    monkeypatch.setattr(
        InboundPipeline,
        "_refresh_identity",
        lambda self: None,
    )
    monkeypatch.setattr(
        InboundPipeline,
        "_init_security",
        lambda self: None,
    )
    p = InboundPipeline({"enabled": True})
    p._allowlist = {123456789012345678}
    p._owners = {123456789012345678}
    p._security = SimpleNamespace(
        check_message=lambda uid, text: SimpleNamespace(
            ok=True, sanitized=text, reason=None, code=None
        )
    )
    return p


@pytest.fixture
def emit_calls(monkeypatch):
    calls: list[dict] = []

    def _capture(event, **kwargs):
        row = {"event": event, **kwargs}
        calls.append(row)

    monkeypatch.setattr("src.gateway.chat_log.emit", _capture)
    return calls


def test_noise_stage_helper():
    assert is_noise_drop_stage("bot")
    assert is_noise_drop_stage("guild")
    assert is_noise_drop_stage("guild_no_mention")
    assert is_noise_drop_stage("dedup")
    assert is_noise_drop_stage("empty")
    assert is_noise_drop_stage("disabled")
    assert not is_noise_drop_stage("ready")
    assert not is_noise_drop_stage("auth")
    assert not is_noise_drop_stage("security")


def test_bot_drop_is_quiet_no_body(pipe, emit_calls):
    """Shipped precheck: bot drop at DEBUG without text_preview."""
    ev = _event(is_bot=True, text="US and Israel preparing to bombard energy targets " * 5)
    result = pipe.precheck(ev)
    assert result.consumed is True
    assert result.run_agent is False
    assert result.stage == "bot"
    assert pipe.metrics.snapshot().get("inbound_dropped_bot", 0) >= 1

    drops = [c for c in emit_calls if c.get("event") == "drop"]
    assert drops, "precheck must emit a drop for bot messages"
    drop = drops[-1]
    assert drop.get("stage") == "bot"
    assert drop.get("level") == logging.DEBUG
    assert drop.get("text_preview") in (None, "")
    # Body must not leak into detail either
    detail = drop.get("detail") or {}
    blob = str(detail)
    assert "bombard" not in blob.lower()
    assert "energy" not in blob.lower()


def test_guild_drop_is_quiet_no_body(pipe, emit_calls):
    ev = _event(
        is_bot=False,
        chat_type="guild",
        guild_id="999",
        text="chart rdw",
        display_name="Watto",
    )
    result = pipe.precheck(ev)
    # Product uses granular guild_* stages (no free-chat without @mention)
    assert result.stage in ("guild", "guild_no_mention", "guild_channel")
    assert is_noise_drop_stage(result.stage)
    assert result.run_agent is False
    drops = [
        c
        for c in emit_calls
        if c.get("event") == "drop" and is_noise_drop_stage(c.get("stage"))
    ]
    assert drops
    assert drops[-1].get("level") == logging.DEBUG
    assert drops[-1].get("text_preview") in (None, "")


def test_human_dm_ready_still_logs_preview(pipe, emit_calls):
    """Regression: real human DMs must still emit ready with text."""
    ev = _event(
        is_bot=False,
        chat_type="dm",
        text="chart rdw",
        display_name="Watto",
        message_id="human-dm-1",
    )
    result = pipe.precheck(ev)
    assert result.run_agent is True
    assert result.stage == "ready"
    ready = [c for c in emit_calls if c.get("event") == "ready"]
    assert ready
    assert ready[-1].get("text_preview") == "chart rdw"
    # ready stays at default INFO (emit default), not forced DEBUG
    assert ready[-1].get("level", logging.INFO) == logging.INFO


def test_dedup_second_message_is_quiet(pipe, emit_calls):
    ev = _event(message_id="same-id", text="first")
    assert pipe.precheck(ev).stage == "ready"
    emit_calls.clear()
    again = pipe.precheck(_event(message_id="same-id", text="duplicate body SECRET"))
    assert again.stage == "dedup"
    drops = [c for c in emit_calls if c.get("event") == "drop"]
    assert drops
    assert drops[-1].get("level") == logging.DEBUG
    assert drops[-1].get("text_preview") in (None, "")
    assert "SECRET" not in str(drops[-1])


def test_emit_inbound_event_bot_is_quiet(monkeypatch):
    """Shipped emit_inbound_event: bots DEBUG + no body (real function)."""
    from src.gateway.discord_bridge import emit_inbound_event

    calls: list[dict] = []

    def _cap(event, **kwargs):
        calls.append({"event": event, **kwargs})

    monkeypatch.setattr("src.gateway.chat_log.emit", _cap)

    body = "White House: Trump deems imposition of tariff-rate quota"
    emit_inbound_event(
        _event(
            is_bot=True,
            chat_type="guild",
            guild_id="1",
            text=body,
            display_name="FinancialJuice",
            user_id="1432377421570642053",
            message_id="1532856990664102131",
        ),
        trace_id="testtrace01",
    )
    assert len(calls) == 1
    assert calls[0]["event"] == "inbound"
    assert calls[0]["level"] == logging.DEBUG
    assert calls[0].get("text_preview") is None
    assert "tariff" not in str(calls[0]).lower()
    assert calls[0]["detail"]["is_bot"] is True


def test_emit_inbound_event_human_keeps_preview(monkeypatch):
    from src.gateway.discord_bridge import emit_inbound_event

    calls: list[dict] = []
    monkeypatch.setattr(
        "src.gateway.chat_log.emit",
        lambda event, **kwargs: calls.append({"event": event, **kwargs}),
    )
    emit_inbound_event(
        _event(is_bot=False, text="chart rdw", display_name="Watto"),
        trace_id="human01",
    )
    assert calls[0]["text_preview"] == "chart rdw"
    assert calls[0].get("level", logging.INFO) == logging.INFO
    assert calls[0]["detail"]["is_bot"] is False


def test_message_to_event_sets_is_bot():
    from src.gateway.discord_bridge import message_to_event

    class _Author:
        id = 1
        bot = True
        display_name = "bot"

    class _Msg:
        id = 9
        guild = None
        channel = SimpleNamespace(id=2)
        author = _Author()
        content = "hi"

    ev = message_to_event(_Msg())
    assert ev.is_bot is True
    assert ev.chat_type == "dm"
