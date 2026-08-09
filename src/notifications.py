"""Simple JSON-file-backed notification store — one file per user."""

import json
from pathlib import Path
from typing import List

DATA_DIR = Path("data/notifications")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _path(user_id: str) -> Path:
    return DATA_DIR / f"user_{user_id}.json"


def _load(user_id: str) -> List[dict]:
    p = _path(user_id)
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text())
    except Exception:
        return []


def _save(user_id: str, items: List[dict]):
    _path(user_id).write_text(json.dumps(items, indent=2))


def get_all(user_id: str) -> List[dict]:
    return _load(user_id)


def unread_count(user_id: str) -> int:
    return sum(1 for n in _load(user_id) if not n.get("read"))


def mark_read(user_id: str, notification_id: str):
    items = _load(user_id)
    for n in items:
        if n.get("id") == notification_id:
            n["read"] = True
            break
    _save(user_id, items)


def mark_all_read(user_id: str):
    items = _load(user_id)
    for n in items:
        n["read"] = True
    _save(user_id, items)


def clear_all(user_id: str):
    p = _path(user_id)
    if p.exists():
        p.write_text("[]")
