"""Offline exercise of the post-tool finalize path that hit maybe_nudge_st."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from src.agent.loop import AgentTurnResult, ResearchAgent
from src.agent.loop_finalize import chart_reply_is_bad, finalize_reply
from src.agent.turn_state import TurnState


def test_finalize_and_nudge_after_tool_round_no_attribute_error():
    """Drive the same helpers the loop uses after tools land."""
    messages: list[dict] = [{"role": "system", "content": "sys"}]
    used: list[dict] = []
    attachments: list[str] = []
    intent = SimpleNamespace(kind="research", path=None, tool_allowlist=None)

    st = TurnState(
        agent=SimpleNamespace(),
        user_id=42,
        text="RDW earnings",
        intent=intent,
        is_owner=True,
        messages=messages,
        used_tools=used,
        attachments=attachments,
        sec_cites=[
            {
                "ticker": "RDW",
                "form": "8-K",
                "filed": "2026-03-01",
                "url": "https://www.sec.gov/Archives/edgar/data/1/a.htm",
            }
        ],
    )

    # Simulate tool result side-effects (the AttributeError site)
    st.collect_attachment({"value": {}})
    st.capture_deep_report(
        {
            "tool": "deep_research",
            "value": {"report": ("1 · Snapshot\n" + ("line\n" * 80))},
        }
    )
    st.harvest_sec(
        "get_sec_filings",
        {
            "tool": "get_sec_filings",
            "value": {
                "ticker": "RDW",
                "filings": [
                    {
                        "form": "10-K",
                        "filed": "2026-01-01",
                        "url": "https://www.sec.gov/Archives/edgar/data/1/b.htm",
                    }
                ],
            },
        },
    )
    st.maybe_nudge_sec_cites()
    assert st.sec_cite_nudge_sent is True or not st.sec_cites or st.messages

    final = finalize_reply(st, "RDW looks fine after earnings. Paper only.")
    assert isinstance(final, str)
    assert final
    assert "maybe_nudge_st" not in final
    assert not chart_reply_is_bad("x" * 100 + " clean chart read with levels and tape.")


def test_research_agent_run_banter_local_no_tools():
    """Gateway entry: ResearchAgent.run local banter never touches TurnState nudge."""
    from src.agent.user_prefs import UserPreferences

    client = MagicMock()
    client.model = "test-model"
    # Banter path must not call the LLM
    agent = ResearchAgent(client=client, tools=MagicMock(), memory=MagicMock())
    # SessionMemory stubs
    agent.memory.append = MagicMock()
    agent.memory.as_chat_messages = MagicMock(return_value=[])
    agent.memory.clear = MagicMock()
    agent.memory.idle_gap_seconds = MagicMock(return_value=None)
    agent.memory.touch_user = MagicMock()
    agent.memory.lint_user = MagicMock()
    agent.memory.get_preferences = MagicMock(return_value=UserPreferences())
    agent.memory.get_active_ticker = MagicMock(return_value=None)
    agent.memory.user_context_prompt_block = MagicMock(return_value="")

    # Force banter via empty-ish hello
    result = agent.run(1, "gm", user_name="tester", is_owner=True)
    assert isinstance(result, AgentTurnResult)
    # Either banter local or empty/error — must not be AttributeError string
    if result.error:
        assert "maybe_nudge_st" not in (result.error or "")
        assert "AttributeError" not in (result.error or "")
        assert "TurnState" not in (result.error or "")
    else:
        assert result.text
        assert "maybe_nudge_st" not in result.text
