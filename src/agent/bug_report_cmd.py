"""Bug / report command for Finbot DMs (agentic local slash path).

Stores via FeedbackDB and DMs all owner IDs so Solo sees it immediately.
Works without full Finbot !commands mode.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

log = logging.getLogger("finbot.bug_report")

# /bug, !bug, /report, !report, /bugreport, !bugreport (+ optional body)
_BUG_RE = re.compile(
    r"^[/!](?:bug|report|bugreport|feedback)\b(?:\s+(.*))?$",
    re.I | re.DOTALL,
)
_QUOTED = re.compile(r'^"([^"]+)"\s+(.+)$', re.DOTALL)
_PIPE = re.compile(r"^(.+?)\s*\|\s*(.+)$", re.DOTALL)


def is_bug_command(text: str) -> bool:
    return bool(_BUG_RE.match((text or "").strip()))


def parse_bug_body(rest: str) -> tuple[str, str] | None:
    """Return (title, description) or None if empty / help-only."""
    raw = (rest or "").strip()
    if not raw or raw.lower() in ("help", "?", "usage"):
        return None
    m = _QUOTED.match(raw)
    if m:
        title, desc = m.group(1).strip(), m.group(2).strip()
        if title and desc:
            return title[:200], desc[:2000]
    m = _PIPE.match(raw)
    if m:
        title, desc = m.group(1).strip(), m.group(2).strip()
        if title and desc:
            return title[:200], desc[:2000]
    # Freeform: first line / first 100 chars as title
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return None
    if len(lines) >= 2:
        title = lines[0][:200]
        desc = "\n".join(lines[1:])[:2000]
        return title, desc or title
    body = lines[0]
    title = body[:100] + ("…" if len(body) > 100 else "")
    return title, body[:2000]


def usage_text() -> str:
    return (
        "**Report a bug to Solo**\n"
        "```\n"
        "/bug <what broke>\n"
        '/bug "short title" longer description…\n'
        "/bug title | longer description\n"
        "```\n"
        "Also: `!bug` · `/report` · `!report`\n"
        "Goes to the feedback log and DMs the owner. Max 5 per hour."
    )


def _token_path() -> Path:
    try:
        from src.discord.config import BOT_TOKEN_FILE

        return Path(BOT_TOKEN_FILE)
    except Exception:
        try:
            from src.agent.secrets_paths import resolve_or_prefer

            return resolve_or_prefer("trading_bot_token.txt")
        except Exception:
            return Path.home() / ".secrets" / "trading_bot_token.txt"


def _owner_ids() -> list[int]:
    try:
        from src.agent.allowlist import resolve_dm_identity

        _allow, owners = resolve_dm_identity()
        return sorted(int(x) for x in owners)
    except Exception:
        return [1417603639618306098]


def _discord_api(token: str, method: str, path: str, body: dict | None = None) -> tuple[int, Any]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"https://discord.com/api/v10{path}",
        data=data,
        method=method,
        headers={
            "Authorization": f"Bot {token}",
            "Content-Type": "application/json",
            "User-Agent": "FinbotBugReport/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")
        return e.code, {"error": err}


def notify_owners_discord(
    *,
    feedback_id: int,
    title: str,
    description: str,
    username: str,
    user_id: str,
    fb_type: str = "bug",
) -> dict[str, Any]:
    """DM each owner with report text + triage button row. Returns {ok, sent, errors}."""
    path = _token_path()
    if not path.is_file():
        log.warning("bug notify: no bot token at %s", path)
        return {"ok": False, "sent": 0, "errors": ["no_token"]}
    token = path.read_text(encoding="utf-8").strip()
    if not token:
        return {"ok": False, "sent": 0, "errors": ["empty_token"]}

    from src.agent.bug_triage_agent import bug_action_components

    owners = _owner_ids()
    # Compact inbound report (buttons carry the actions)
    desc = " ".join(str(description or "").split())
    if len(desc) > 900:
        desc = desc[:900].rsplit(" ", 1)[0] + "."
    content = (
        f"BUG #{feedback_id}  from {username} (`{user_id}`)\n"
        f"{title[:160]}\n"
        f"{desc}\n\n"
        f"Triage → implement → pytest applies a real patch + runs tests (reverts on fail)."
    )
    if len(content) > 1900:
        content = content[:1890].rsplit(" ", 1)[0] + "."

    body = {
        "content": content,
        "components": bug_action_components(feedback_id),
    }

    sent = 0
    errors: list[str] = []
    for oid in owners:
        st, ch = _discord_api(token, "POST", "/users/@me/channels", {"recipient_id": str(oid)})
        if st not in (200, 201) or not isinstance(ch, dict) or "id" not in ch:
            errors.append(f"dm_open_{oid}:{st}")
            log.warning("bug notify open DM failed owner=%s status=%s", oid, st)
            continue
        st2, msg = _discord_api(
            token, "POST", f"/channels/{ch['id']}/messages", body
        )
        if st2 not in (200, 201):
            errors.append(f"dm_send_{oid}:{st2}")
            log.warning("bug notify send failed owner=%s status=%s body=%s", oid, st2, str(msg)[:200])
            continue
        sent += 1
    return {"ok": sent > 0, "sent": sent, "errors": errors}


def handle_bug_command(
    text: str,
    user_id: int,
    *,
    display_name: str = "",
) -> str | None:
    """
    If text is a bug/report command, store + notify owners and return user reply.
    Returns None if not a bug command.
    """
    m = _BUG_RE.match((text or "").strip())
    if not m:
        return None
    rest = (m.group(1) or "").strip()
    parsed = parse_bug_body(rest)
    if parsed is None:
        return usage_text()

    title, description = parsed
    username = (display_name or str(user_id)).strip() or str(user_id)
    uid = str(user_id)

    try:
        from src.feedback import get_feedback_db

        db = get_feedback_db()
        if db.count_recent(uid, window_seconds=3600) >= 5:
            return "Rate limited — max 5 bug reports per hour. Ping Solo if urgent."
        item = db.create(uid, username, "bug", title, description)
    except ValueError as e:
        return f"Could not save report: {e}"
    except Exception as e:
        log.exception("feedback create failed")
        return f"Could not save report ({type(e).__name__}). Try again."

    fid = int(item.get("id") or 0)
    notify = notify_owners_discord(
        feedback_id=fid,
        title=title,
        description=description,
        username=username,
        user_id=uid,
        fb_type="bug",
    )
    if notify.get("ok"):
        dm_note = "Solo was notified by DM."
    else:
        dm_note = "Saved to the log; owner DM may have failed (check later)."
        log.warning("owner DM notify incomplete: %s", notify)

    return (
        f"**Bug #{fid} logged.** Thanks.\n"
        f"**Title:** {title}\n"
        f"{dm_note}\n"
        f"You can send another with `/bug …` if needed."
    )
