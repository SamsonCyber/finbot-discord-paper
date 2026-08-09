"""
Structured agent Discord chat logging for debugging production turns.

Writes:
  1. JSONL file: data/logs/finbot_chat.jsonl (or FINBOT_CHAT_LOG path)
  2. Python logging under logger "finbot.chat" (journalctl -u raven-bot)

Each turn gets a short trace_id so you can grep one conversation across stages.

Never log secrets: text is redacted + truncated.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from contextvars import ContextVar
from pathlib import Path
from typing import Any

log = logging.getLogger("finbot.chat")

_trace_id: ContextVar[str | None] = ContextVar("finbot_chat_trace", default=None)
_lock = threading.Lock()
_configured = False


def _default_log_path() -> Path:
    env = (os.environ.get("FINBOT_CHAT_LOG") or "").strip()
    if env:
        return Path(env)
    root = Path(__file__).resolve().parents[2]
    return root / "data" / "logs" / "finbot_chat.jsonl"


def setup_finbot_logging(
    *,
    level: str | None = None,
    also_console: bool = True,
) -> None:
    """Idempotent setup for finbot.* loggers (call once from bot main)."""
    global _configured
    if _configured:
        return
    lvl_name = (level or os.environ.get("FINBOT_LOG_LEVEL") or "INFO").upper()
    lvl = getattr(logging, lvl_name, logging.INFO)

    root = logging.getLogger("finbot")
    root.setLevel(lvl)
    # Avoid double handlers on reload
    if not root.handlers:
        fmt = logging.Formatter(
            "%(asctime)s %(levelname)s [%(name)s] %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        # File for full agent tree
        try:
            log_dir = _default_log_path().parent
            log_dir.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(
                log_dir / "finbot.log",
                encoding="utf-8",
            )
            fh.setFormatter(fmt)
            fh.setLevel(lvl)
            root.addHandler(fh)
        except OSError as e:
            logging.getLogger(__name__).warning("finbot file log unavailable: %s", e)

        if also_console:
            sh = logging.StreamHandler()
            sh.setFormatter(fmt)
            sh.setLevel(lvl)
            root.addHandler(sh)

    # Make noisy libs quieter
    logging.getLogger("discord").setLevel(logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    _configured = True
    root.info(
        "finbot logging ready level=%s chat_jsonl=%s",
        lvl_name,
        _default_log_path(),
    )


def new_trace_id() -> str:
    return uuid.uuid4().hex[:12]


def current_trace_id() -> str | None:
    return _trace_id.get()


def set_trace_id(tid: str) -> None:
    _trace_id.set(tid)


def clear_trace_id() -> None:
    _trace_id.set(None)


def _redact_preview(text: str | None, max_len: int = 160) -> str:
    if not text:
        return ""
    try:
        from src.agent.security import redact_secrets

        t = redact_secrets(str(text))
    except Exception:
        t = str(text)
    t = t.replace("\n", "\\n")
    if len(t) > max_len:
        return t[: max_len - 1] + "…"
    return t


def emit(
    event: str,
    *,
    stage: str = "",
    user_id: int | str | None = None,
    message_id: str | None = None,
    detail: dict[str, Any] | None = None,
    level: int = logging.INFO,
    text_preview: str | None = None,
    error: str | None = None,
    latency_ms: float | None = None,
    tools: list[str] | None = None,
    trace_id: str | None = None,
) -> None:
    """One structured log line + JSONL append."""
    tid = trace_id or current_trace_id() or "-"
    row: dict[str, Any] = {
        "ts": time.time(),
        "ts_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "trace": tid,
        "event": event,
        "stage": stage or event,
    }
    if user_id is not None:
        try:
            row["user_id"] = int(user_id)
        except (TypeError, ValueError):
            row["user_id"] = str(user_id)
    if message_id:
        row["message_id"] = str(message_id)
    if text_preview is not None:
        row["text"] = _redact_preview(text_preview)
    if error:
        row["error"] = _redact_preview(error, 400)
    if latency_ms is not None:
        row["latency_ms"] = round(float(latency_ms), 1)
    if tools:
        row["tools"] = list(tools)[:20]
    if detail:
        # Shallow copy; redact string values lightly
        clean: dict[str, Any] = {}
        for k, v in detail.items():
            if isinstance(v, str):
                clean[k] = _redact_preview(v, 240)
            elif isinstance(v, (int, float, bool)) or v is None:
                clean[k] = v
            elif isinstance(v, (list, tuple)):
                clean[k] = list(v)[:20]
            else:
                clean[k] = _redact_preview(str(v), 200)
        row["detail"] = clean

    # Human-readable line for journal
    parts = [f"trace={tid}", f"event={event}"]
    if stage and stage != event:
        parts.append(f"stage={stage}")
    if user_id is not None:
        parts.append(f"user={user_id}")
    if latency_ms is not None:
        parts.append(f"ms={row['latency_ms']}")
    if tools:
        parts.append(f"tools={','.join(tools[:8])}")
    if error:
        parts.append(f"err={row['error']}")
    if text_preview:
        parts.append(f"text={row.get('text', '')}")
    log.log(level, " | ".join(parts))

    # JSONL for grepping / postmortem
    path = _default_log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(row, default=str) + "\n"
        with _lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(line)
    except OSError as e:
        log.warning("chat jsonl write failed: %s", e)


class TurnTimer:
    """Simple wall-clock timer for one stage or whole turn."""

    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    def ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000.0
