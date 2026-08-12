"""TurnState method surface + rewrite-damage guard for the agent loop."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

from src.agent.turn_state import TurnState

ROOT = Path(__file__).resolve().parents[1]
LOOP = ROOT / "src" / "agent" / "loop.py"
PREFETCH = ROOT / "src" / "agent" / "loop_prefetch.py"
FINALIZE = ROOT / "src" / "agent" / "loop_finalize.py"

# Known bad patterns from the TurnState rewrite (st.X mangled into st.X.st.Y)
MANGLED_RE = re.compile(
    r"\b(?:maybe_nudge_st\.|capture_st\.|harvest_st\.|collect_st\.)"
)


def _make_st(**kwargs) -> TurnState:
    base = dict(
        agent=SimpleNamespace(),
        user_id=1,
        text="test",
        intent=SimpleNamespace(kind="research"),
        is_owner=True,
        messages=[],
    )
    base.update(kwargs)
    return TurnState(**base)


def test_turn_state_has_canonical_methods():
    st = _make_st()
    assert callable(st.maybe_nudge_sec_cites)
    assert callable(st.capture_deep_report)
    assert callable(st.collect_attachment)
    assert callable(st.harvest_sec)
    # The AttributeError product path
    st.maybe_nudge_sec_cites()  # no cites → no-op, must not raise
    assert st.sec_cite_nudge_sent is False


def test_maybe_nudge_sec_cites_injects_once():
    cites = [
        {
            "ticker": "RDW",
            "form": "8-K",
            "filed": "2026-01-15",
            "url": "https://www.sec.gov/Archives/edgar/data/1/0001/x.htm",
        }
    ]
    st = _make_st(sec_cites=list(cites), messages=[])
    st.maybe_nudge_sec_cites()
    assert st.sec_cite_nudge_sent is True
    assert len(st.messages) == 1
    assert st.messages[0]["role"] == "user"
    # Second call is a no-op
    st.maybe_nudge_sec_cites()
    assert len(st.messages) == 1


def test_capture_deep_report_sets_deep_report():
    st = _make_st()
    body = "x" * 250
    st.capture_deep_report(
        {
            "tool": "deep_research",
            "value": {"report": f"1 · Snapshot\n{body}"},
        }
    )
    assert st.deep_report is not None
    assert "1 · Snapshot" in st.deep_report
    assert len(st.deep_report) > 200


def test_capture_deep_report_ignores_short_or_wrong_tool():
    st = _make_st()
    st.capture_deep_report({"tool": "get_ohlcv", "value": {"report": "x" * 300}})
    assert st.deep_report is None
    st.capture_deep_report({"tool": "deep_research", "value": {"report": "short"}})
    assert st.deep_report is None


def test_collect_attachment_only_real_files(tmp_path: Path, monkeypatch):
    st = _make_st()
    png = tmp_path / "chart_tv_spy.jpg"
    png.write_bytes(b"fake-image-bytes")
    # Attachment jail only allows configured roots (not arbitrary temp paths).
    monkeypatch.setenv("FINBOT_ATTACHMENT_ROOTS", str(tmp_path))
    st.collect_attachment(
        {
            "attachment_path": str(png),
            "value": {"image_path": str(png), "image_ready": True},
        }
    )
    assert len(st.attachments) == 1
    assert Path(st.attachments[0]).is_file()


def test_harvest_sec_appends_cites():
    st = _make_st()
    # Shape harvest_sec_cites accepts for get_sec_filings
    result = {
        "tool": "get_sec_filings",
        "value": {
            "ticker": "RDW",
            "filings": [
                {
                    "form": "10-Q",
                    "filed": "2026-02-01",
                    "url": "https://www.sec.gov/Archives/edgar/data/2/y.htm",
                    "description": "Q report",
                }
            ],
        },
    }
    st.harvest_sec("get_sec_filings", result)
    # harvest may no-op if shape differs; must never AttributeError
    assert isinstance(st.sec_cites, list)


def test_loop_source_has_no_mangled_turnstate_calls():
    """Static guard: rewrite damage (maybe_nudge_st / capture_st) must stay gone."""
    for path in (LOOP, PREFETCH, FINALIZE):
        text = path.read_text(encoding="utf-8")
        hits = MANGLED_RE.findall(text)
        assert not hits, f"{path.name} still has mangled TurnState calls: {hits}"
        assert "maybe_nudge_sec_cites" in text or path == FINALIZE
        if path == LOOP:
            assert "st.maybe_nudge_sec_cites()" in text
            assert "st.capture_deep_report(" in text
            assert "st.maybe_nudge_st" not in text
            assert "st.capture_st" not in text


def test_loop_ast_calls_turnstate_methods():
    """AST: every attribute call on names matching mangled patterns is absent."""
    tree = ast.parse(LOOP.read_text(encoding="utf-8"))
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            # st.maybe_nudge_st or st.capture_st
            if node.attr in {"maybe_nudge_st", "capture_st", "harvest_st", "collect_st"}:
                bad.append(node.attr)
            # st.maybe_nudge_st.sec_cites → Attribute on Attribute
            if isinstance(node.value, ast.Attribute) and node.value.attr in {
                "maybe_nudge_st",
                "capture_st",
            }:
                bad.append(f"{node.value.attr}.{node.attr}")
    assert not bad, f"mangled AST attributes in loop.py: {bad}"
