"""Guild command authorization pure helpers."""

from __future__ import annotations

from src.discord.guild_authz import (
    feedback_action_allowed,
    feedback_list_scope,
    is_owner_user,
    owner_id_set,
    watchlist_mutate_allowed,
)


def test_owner_id_set_parses_env():
    owners = owner_id_set("111, 222 , #ignored\n,333")
    # comments not in parser — only commas. Still:
    assert "111" in owners
    assert "222" in owners
    assert "333" in owners


def test_is_owner_user():
    owners = {"999", "1000"}
    assert is_owner_user(999, owner_ids=owners) is True
    assert is_owner_user("1000", owner_ids=owners) is True
    assert is_owner_user(1, owner_ids=owners) is False


def test_feedback_admin_actions_owner_only():
    assert feedback_action_allowed("list", is_owner=True) is True
    assert feedback_action_allowed("list", is_owner=False) is False
    assert feedback_action_allowed("resolve", is_owner=False) is False
    assert feedback_action_allowed("ack", is_owner=True) is True
    assert feedback_action_allowed("bug", is_owner=False) is True
    assert feedback_action_allowed("suggest", is_owner=False) is True


def test_feedback_list_scope():
    assert feedback_list_scope(is_owner=True) == "all"
    assert feedback_list_scope(is_owner=False) == "self"


def test_watchlist_mutate_owner_only():
    assert watchlist_mutate_allowed("add", is_owner=False) is False
    assert watchlist_mutate_allowed("remove", is_owner=False) is False
    assert watchlist_mutate_allowed("discover", is_owner=False) is False
    assert watchlist_mutate_allowed("add", is_owner=True) is True
    assert watchlist_mutate_allowed("scan", is_owner=False) is True
    assert watchlist_mutate_allowed("watchlist", is_owner=False) is True
