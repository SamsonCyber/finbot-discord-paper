"""Full /help surface for agentic agent (local_commands)."""

from __future__ import annotations

from src.agent.local_commands import (
    HELP_TEXT,
    build_help,
    handle_local_command,
    parse_help_topic,
)


def test_parse_help_topic_variants():
    assert parse_help_topic("/help") == ""
    assert parse_help_topic("!help") == ""
    assert parse_help_topic("help") == ""
    assert parse_help_topic("/help deep") == "deep"
    assert parse_help_topic("!help charts") == "charts"
    assert parse_help_topic("help prefs") == "prefs"
    assert parse_help_topic("HELP ALL") == "all"
    assert parse_help_topic("not help") is None
    assert parse_help_topic("/status") is None


def test_build_help_overview_has_topics():
    text = build_help(None, is_owner=False)
    assert "agent" in text
    assert "/help talk" in text
    # friend overview should not list owner controls
    assert "Owners:" not in text
    assert "/kill" not in text


def test_build_help_owner_overview_lists_ops():
    text = build_help(None, is_owner=True)
    assert "/status" in text
    assert "/kill" in text
    assert "owners" in text


def test_build_help_topics_have_substance():
    for topic in ("talk", "deep", "charts", "prefs", "thesis", "pine", "scan", "session"):
        body = build_help(topic, is_owner=False)
        assert len(body) > 80, topic
        assert "Unknown help topic" not in body


def test_build_help_all_is_long():
    full = build_help("all", is_owner=False)
    assert "Deep research" in full
    assert "Preferences" in full
    assert "Session controls" in full
    assert "Owner controls" not in full
    owner_full = build_help("all", is_owner=True)
    assert "Owner controls" in owner_full


def test_build_help_unknown_topic():
    text = build_help("bananas", is_owner=False)
    assert "Unknown help topic" in text
    assert "talk" in text


def test_owners_section_gated():
    friend = build_help("owners", is_owner=False)
    assert "owners only" in friend.lower() or "Owner controls are for" in friend
    owner = build_help("owners", is_owner=True)
    assert "/kill" in owner
    assert "/metrics" in owner


def test_handle_local_command_help():
    out = handle_local_command(
        "/help deep",
        user_id=1,
        is_owner=False,
        security=None,
        allowlist_size=1,
    )
    assert out is not None
    assert "Deep research" in out

    bare = handle_local_command(
        "help",
        user_id=1,
        is_owner=False,
        security=None,
        allowlist_size=1,
    )
    assert bare is not None
    assert "agent" in bare


def test_help_text_backward_compat():
    assert "agent" in HELP_TEXT
    assert HELP_TEXT == build_help(None, is_owner=False)
