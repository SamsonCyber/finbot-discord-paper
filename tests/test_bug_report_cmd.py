"""Bug report local command — parse + store (no live Discord)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from src.agent.bug_report_cmd import (
    handle_bug_command,
    is_bug_command,
    parse_bug_body,
    usage_text,
)
from src.feedback import FeedbackDB


def test_is_bug_command() -> None:
    assert is_bug_command("/bug charts broken")
    assert is_bug_command("!report something")
    assert is_bug_command("/bugreport")
    assert not is_bug_command("/status")
    assert not is_bug_command("chart NVDA")


def test_parse_bug_body_forms() -> None:
    assert parse_bug_body("") is None
    assert parse_bug_body("help") is None
    t, d = parse_bug_body(' "Chart blank" NVDA after MTF ')
    assert t == "Chart blank"
    assert "NVDA" in d
    t2, d2 = parse_bug_body("Charts | blank after zoom")
    assert t2 == "Charts"
    assert "blank" in d2
    t3, d3 = parse_bug_body("single freeform issue about charts")
    assert "charts" in d3.lower()
    assert t3


def test_handle_bug_stores_and_notifies(tmp_path: Path) -> None:
    db = FeedbackDB(db_path=tmp_path / "fb.db")

    def _fake_notify(**kwargs):
        return {"ok": True, "sent": 1, "errors": []}

    with (
        patch("src.feedback.get_feedback_db", return_value=db),
        patch("src.agent.bug_report_cmd.notify_owners_discord", side_effect=_fake_notify),
    ):
        reply = handle_bug_command(
            '/bug "TV timeout" chart hangs 90s on ONDS',
            705920450428928067,
            display_name="Friend",
        )
    assert reply is not None
    assert "Bug #" in reply
    assert "logged" in reply.lower()
    items = db.list_by_user("705920450428928067")
    assert len(items) == 1
    assert items[0]["title"] == "TV timeout"
    assert "ONDS" in items[0]["description"]
    assert items[0]["type"] == "bug"


def test_handle_bug_usage() -> None:
    r = handle_bug_command("/bug", 1, display_name="x")
    assert r is not None
    assert "Report a bug" in r or "/bug" in r
    assert usage_text()


def test_bug_action_components_shape() -> None:
    from src.agent.bug_triage_agent import bug_action_components, disabled_components

    comps = bug_action_components(42)
    assert comps[0]["type"] == 1
    ids = [c["custom_id"] for c in comps[0]["components"]]
    assert "bug:triage:42" in ids
    assert "bug:dismiss:42" in ids
    assert "bug:ack:42" in ids
    assert any("implement" in (c.get("label") or "").lower() for c in comps[0]["components"])
    dis = disabled_components(42, note="triage started")
    assert dis[0]["components"][0]["disabled"] is True


def test_format_triage_message_shows_pytest() -> None:
    from src.agent.bug_triage_agent import format_triage_message

    msg = format_triage_message(
        7,
        {
            "ok": True,
            "title": "HTML escape",
            "db_status": "auto-fixed",
            "triage": {
                "severity": "medium",
                "area": "data",
                "hypothesis": "html.escape in _sanitize",
            },
            "implementation": {
                "diagnosis": "html.escape stores entities in the feedback DB for Discord readers.",
                "patches_applied": [{"path": "src/feedback.py"}],
                "test_write": {"path": "tests/test_feedback_sanitize.py"},
                "pytest": {
                    "passed": True,
                    "exit_code": 0,
                    "cmd": ["python", "-m", "pytest", "tests/test_feedback_sanitize.py", "-q"],
                    "stdout_tail": "...                    [100%]\n3 passed in 0.08s\n",
                    "stderr_tail": "",
                },
                "reverted_on_fail": False,
                "status": "auto-fixed",
            },
        },
    )
    assert "FIXED" in msg
    assert "#7" in msg
    assert "PASS" in msg
    assert "src/feedback.py" in msg
    assert "3 passed" in msg
    assert "[100%]" not in msg
    assert "E2E:" not in msg


def test_format_no_patch_is_clear() -> None:
    from src.agent.bug_triage_agent import format_triage_message

    msg = format_triage_message(
        9,
        {
            "ok": False,
            "title": "something vague",
            "db_status": "needs-human",
            "triage": {"severity": "low", "area": "unknown", "hypothesis": "unclear"},
            "implementation": {
                "patches_applied": [],
                "patch_errors": [],
                "plan_source": "llm",
                "pytest": None,
                "status": "needs-human",
            },
        },
    )
    assert "NO PATCH" in msg
    assert "not run" in msg.lower() or "pytest: not run" in msg
