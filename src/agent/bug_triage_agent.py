"""Owner-triggered bug triage + implement + pytest for Finbot reports.

Button on owner DM:
  Spawn triage → implement → run real pytest → DM Solo with proof.

Not plan-only. Patches applied under src/ and tests/ only; pytest must pass
or changes are reverted.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

log = logging.getLogger("finbot.bug_triage")

TRIAGE_SYSTEM = (
    "You are Finbot's bug triage lead for market-maker-sim / Raven Discord agent. "
    "Diagnose carefully. Prefer root causes in Finbot: src/agent, src/gateway, "
    "src/discord, chart tools, LLM provider, src/feedback.py. "
    "Output ONE JSON object only, no markdown fences."
)


def _extract_json(text: str) -> dict[str, Any]:
    import re

    raw = (text or "").strip()
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if not m:
        return {"raw": raw[:4000]}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"raw": raw[:4000]}


def _llm_json(system: str, user: str, *, max_tokens: int = 2500) -> dict[str, Any]:
    from src.agent.grok_client import GrokClient

    client = GrokClient()
    try:
        msg = client.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
            max_tokens=max_tokens,
            tools=None,
        )
        content = (msg.get("content") or "") if isinstance(msg, dict) else str(msg)
        return _extract_json(content)
    finally:
        try:
            client.close()
        except Exception:
            pass


def run_triage_implement_test_sync(feedback_id: int) -> dict[str, Any]:
    """Triage → implement patches → pytest. Sync; use via to_thread."""
    from src.agent.bug_implementer import implement_and_test
    from src.feedback import get_feedback_db

    db = get_feedback_db()
    item = db.get(feedback_id)
    if not item:
        return {"ok": False, "error": f"feedback #{feedback_id} not found"}

    title = str(item.get("title") or "")
    description = str(item.get("description") or "")
    username = str(item.get("username") or "")
    user_id = str(item.get("user_id") or "")

    db.update_status(feedback_id, "investigating")

    triage_user = (
        f"BUG #{feedback_id}\n"
        f"From: {username} ({user_id})\n"
        f"Title: {title}\n"
        f"Description:\n{description}\n\n"
        "Return JSON with keys:\n"
        "severity (low|medium|high),\n"
        "area (e.g. charts|gateway|llm|discord|data|unknown),\n"
        "hypothesis (string),\n"
        "likely_files (string array of paths under src/ or tests/),\n"
        "repro_steps (string array),\n"
        "summary (2-4 sentences)."
    )
    triage = _llm_json(TRIAGE_SYSTEM, triage_user, max_tokens=1800)

    impl = implement_and_test(title=title, description=description, triage=triage)

    report = {
        "feedback_id": feedback_id,
        "pipeline": "triage_implement_pytest",
        "ok": bool(impl.get("ok")),
        "title": title,
        "username": username,
        "triage": triage,
        "implementation": impl,
        "db_status": impl.get("status") or "needs-human",
    }

    status = str(impl.get("status") or "needs-human")
    if status not in {
        "open",
        "acknowledged",
        "investigating",
        "auto-fixed",
        "needs-human",
        "done",
        "wont-fix",
    }:
        status = "needs-human"

    try:
        db.set_agent_report(feedback_id, json.dumps(report, indent=2), status)
    except Exception as e:
        log.exception("failed to save agent report: %s", e)

    report["db_status"] = status
    return report


# Back-compat name used by bug_interaction
def run_triage_sync(feedback_id: int) -> dict[str, Any]:
    return run_triage_implement_test_sync(feedback_id)


# One implement job per feedback id (stops double DMs / racing re-runs).
_jobs_lock = asyncio.Lock()
_active_jobs: set[int] = set()


async def spawn_triage_and_remediate(feedback_id: int) -> dict[str, Any]:
    """Async: implement+test off event loop, then DM owner with proof (once)."""
    fid = int(feedback_id)
    async with _jobs_lock:
        if fid in _active_jobs:
            return {
                "ok": False,
                "error": "already_running",
                "feedback_id": fid,
                "skipped": True,
            }
        _active_jobs.add(fid)
    try:
        report = await asyncio.to_thread(run_triage_implement_test_sync, fid)
        await notify_owner_triage_result(fid, report)
        return report
    finally:
        async with _jobs_lock:
            _active_jobs.discard(fid)


def _clip_sentence(text: str, max_len: int = 320) -> str:
    s = " ".join(str(text or "").split())
    if len(s) <= max_len:
        return s
    cut = s[: max_len - 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut + "."


def _clean_pytest_output(raw: str, *, max_lines: int = 6) -> str:
    """Drop progress dots / noise; keep the pass/fail line."""
    keep: list[str] = []
    for line in (raw or "").splitlines():
        t = line.strip()
        if not t:
            continue
        # pytest progress bars: "..... [100%]" or "..."
        if t.startswith("...") and ("%" in t or t.replace(".", "").strip() == ""):
            continue
        if set(t) <= {".", " "}:
            continue
        if t in {"===========================", "---------------------------"}:
            continue
        keep.append(t)
    if not keep:
        return ""
    return "\n".join(keep[-max_lines:])


def format_triage_message(feedback_id: int, report: dict[str, Any]) -> str:
    """Compact owner DM: verdict first, proof second. No process fluff."""
    if report.get("skipped"):
        return f"Bug #{feedback_id}: implement already running. Wait for the result DM."

    if report.get("error") and not report.get("implementation"):
        return f"Bug #{feedback_id} failed: {report.get('error')}"

    triage = report.get("triage") if isinstance(report.get("triage"), dict) else {}
    impl = report.get("implementation") if isinstance(report.get("implementation"), dict) else {}
    pytest = impl.get("pytest") if isinstance(impl.get("pytest"), dict) else {}
    applied = impl.get("patches_applied") or []
    passed = pytest.get("passed")
    ok = bool(report.get("ok") and passed and applied)

    title = str(report.get("title") or "untitled")[:120]
    sev = str(triage.get("severity") or "?").lower()
    area = str(triage.get("area") or "?").lower()
    diagnosis = _clip_sentence(
        impl.get("diagnosis") or triage.get("hypothesis") or triage.get("summary") or "",
        280,
    )

    if ok:
        head = f"FIXED  Bug #{feedback_id}"
    elif passed is False:
        head = f"FAILED  Bug #{feedback_id}  (changes reverted)"
    elif not applied:
        head = f"NO PATCH  Bug #{feedback_id}"
    else:
        head = f"NEEDS HUMAN  Bug #{feedback_id}"

    lines = [
        head,
        f"{title}",
        f"{sev} · {area}",
    ]
    if diagnosis:
        lines.append(diagnosis)

    if applied:
        paths = [str(p.get("path") if isinstance(p, dict) else p) for p in applied]
        lines.append("changed: " + ", ".join(paths[:10]))
    else:
        errs = impl.get("patch_errors") or []
        if errs:
            lines.append("patch errors: " + "; ".join(str(e) for e in errs[:4]))
        elif impl.get("plan_source") == "llm":
            lines.append("no applyable patch from model (empty or non-matching old_string)")
        else:
            lines.append("no patch applied")

    tw = impl.get("test_write") if isinstance(impl.get("test_write"), dict) else {}
    if tw.get("path"):
        lines.append(f"test: {tw.get('path')}")

    if passed is True:
        out = _clean_pytest_output(str(pytest.get("stdout_tail") or ""))
        # Prefer a single summary line like "3 passed in 0.08s"
        summary_line = ""
        for ln in reversed(out.splitlines()):
            low = ln.lower()
            if "passed" in low or "failed" in low or "error" in low:
                summary_line = ln
                break
        lines.append(f"pytest: PASS  {summary_line}".rstrip())
    elif passed is False:
        out = _clean_pytest_output(
            str(pytest.get("stdout_tail") or "") + "\n" + str(pytest.get("stderr_tail") or "")
        )
        lines.append(f"pytest: FAIL  exit {pytest.get('exit_code')}")
        if out:
            lines.append(out[:500])
    else:
        lines.append("pytest: not run")

    status = report.get("db_status") or impl.get("status") or "?"
    lines.append(f"status: {status}")

    # Hard cap; prefer full short lines over mid-word cut
    text = "\n".join(lines)
    if len(text) > 1800:
        text = text[:1790].rsplit("\n", 1)[0] + "\n…"
    return text


async def notify_owner_triage_result(feedback_id: int, report: dict[str, Any]) -> None:
    if report.get("skipped"):
        return
    from src.agent.bug_report_cmd import _discord_api, _owner_ids, _token_path

    path = _token_path()
    if not path.is_file():
        return
    token = path.read_text(encoding="utf-8").strip()
    if not token:
        return
    content = format_triage_message(feedback_id, report)
    for oid in _owner_ids():
        st, ch = _discord_api(token, "POST", "/users/@me/channels", {"recipient_id": str(oid)})
        if st not in (200, 201) or not isinstance(ch, dict) or "id" not in ch:
            log.warning("result DM open failed owner=%s st=%s", oid, st)
            continue
        st2, _msg = _discord_api(
            token, "POST", f"/channels/{ch['id']}/messages", {"content": content}
        )
        if st2 not in (200, 201):
            log.warning("result DM send failed owner=%s st=%s", oid, st2)


def bug_action_components(feedback_id: int) -> list[dict[str, Any]]:
    fid = int(feedback_id)
    return [
        {
            "type": 1,
            "components": [
                {
                    "type": 2,
                    "style": 3,
                    "label": "Triage → implement → pytest",
                    "custom_id": f"bug:triage:{fid}",
                },
                {
                    "type": 2,
                    "style": 2,
                    "label": "Ack only",
                    "custom_id": f"bug:ack:{fid}",
                },
                {
                    "type": 2,
                    "style": 4,
                    "label": "Dismiss",
                    "custom_id": f"bug:dismiss:{fid}",
                },
            ],
        }
    ]


def disabled_components(feedback_id: int, *, note: str = "done") -> list[dict[str, Any]]:
    fid = int(feedback_id)
    return [
        {
            "type": 1,
            "components": [
                {
                    "type": 2,
                    "style": 2,
                    "label": f"Action: {note}"[:80],
                    "custom_id": f"bug:done:{fid}",
                    "disabled": True,
                }
            ],
        }
    ]
