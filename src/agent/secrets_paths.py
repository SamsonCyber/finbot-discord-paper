"""Agent secrets directory resolution (P2.5 / P2.6).

Production CT should set:

  FINBOT_SECRETS_DIR=/opt/finbot/secrets

That directory is mode 700, files mode 600, and contains **only** agent
runtime secrets (not the full desktop ~/.secrets tree).

Resolve order for a named file:
1. $FINBOT_SECRETS_DIR/<name>
2. ~/.secrets/finbot/<name>  (optional split under home)
3. ~/.secrets/<name>         (legacy desktop path)

Never log file contents.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_CT_SECRETS = Path("/opt/finbot/secrets")

# Files the agent process is allowed to need. Documented inventory.
AGENT_SECRET_FILES = (
    "trading_bot_token.txt",  # Discord bot token
    "minimax_api_key.txt",  # MiniMax coding-plan / API key (default LLM)
    "MINIMAX_API_KEY.txt",  # alias
    "xai_oauth_token.txt",  # SuperGrok OAuth JWT (optional provider)
    "xai_api_key.txt",  # legacy filename; still OAuth bearer content
    "grok_api_key.txt",  # legacy alias
    "finbot_dm_pin.txt",
    "finbot_dm_allowlist.txt",
    "x_bearer_token.txt",  # optional X API read bearer
    "raven_chart_token.txt",  # optional chart host token
    "brave_search_api_key.txt",  # optional Brave web search (RSS fallback)
    "brave_api_key.txt",  # alias
    "bing_search_api_key.txt",  # optional Bing web search
    "serpapi_key.txt",  # optional SerpAPI Google
    "serpapi_api_key.txt",  # alias
)


def secrets_dirs() -> list[Path]:
    """Ordered search roots for secret files."""
    dirs: list[Path] = []
    env = (os.environ.get("FINBOT_SECRETS_DIR") or "").strip()
    if env:
        dirs.append(Path(env).expanduser())
    # Explicit CT default if present (Linux agent host)
    if DEFAULT_CT_SECRETS.is_dir():
        dirs.append(DEFAULT_CT_SECRETS)
    home_finbot = Path.home() / ".secrets" / "finbot"
    if home_finbot.is_dir():
        dirs.append(home_finbot)
    home = Path.home() / ".secrets"
    dirs.append(home)
    # de-dupe while preserving order
    seen = set()
    out: list[Path] = []
    for d in dirs:
        key = str(d.resolve()) if d.exists() else str(d)
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def resolve_secret_file(name: str) -> Path | None:
    """Return first existing path for a secret basename, or None."""
    base = Path(name).name  # never allow path traversal via name
    if base != name or ".." in name or "/" in name or "\\" in name:
        return None
    for root in secrets_dirs():
        p = root / base
        if p.is_file():
            return p
    return None


def resolve_or_prefer(name: str) -> Path:
    """Existing secret file, or preferred write path for that basename.

    Single definition for bot token, pin, allowlist, chart token, etc.
    Never allows path traversal via name.
    """
    base = Path(name).name
    if base != name or ".." in name or "/" in name or "\\" in name:
        return prefer_secrets_dir() / "invalid_secret_name"
    found = resolve_secret_file(base)
    if found:
        return found
    try:
        return prefer_secrets_dir() / base
    except Exception:
        return Path.home() / ".secrets" / base


def read_secret(name: str) -> str:
    """Read secret file contents (strip). Empty string if missing."""
    path = resolve_secret_file(name)
    if not path:
        return ""
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def read_secret_first_line(name: str) -> str:
    raw = read_secret(name)
    if not raw:
        return ""
    return raw.splitlines()[0].strip()


def prefer_secrets_dir() -> Path:
    """Directory operators should write new secrets into."""
    env = (os.environ.get("FINBOT_SECRETS_DIR") or "").strip()
    if env:
        return Path(env).expanduser()
    if os.name != "nt" and Path("/opt/finbot").exists():
        return DEFAULT_CT_SECRETS
    return Path.home() / ".secrets" / "finbot"


def inventory_present() -> dict:
    """Which agent secret files exist (names only, no values)."""
    found = {}
    for name in AGENT_SECRET_FILES:
        p = resolve_secret_file(name)
        found[name] = str(p) if p else None
    return found
