"""
Agent DM security controls.

Layers:
1. Kill switch (global halt)
2. Allowlist (identity) - callers still enforce
3. Optional session PIN for non-owners
4. Per-user rate limits
5. Input size + injection heuristics
6. Secret redaction on outputs / tool JSON
7. Append-only audit log

Control plane = Discord user ID on allowlist (+ PIN if required).
Everything in the message body is data plane (untrusted).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import defaultdict, deque
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("equity_research.security")

# Bound during an agent turn so tools can audit with the real Discord user id.
_AUDIT_USER_ID: ContextVar[int] = ContextVar("finbot_audit_user_id", default=0)


def set_audit_user_id(user_id: int) -> None:
    _AUDIT_USER_ID.set(int(user_id))


def get_audit_user_id() -> int:
    return int(_AUDIT_USER_ID.get() or 0)


DEFAULT_DATA = Path(__file__).parents[2] / "data"
KILL_SWITCH_FILE = DEFAULT_DATA / "dm_kill_switch"
AUDIT_LOG_FILE = DEFAULT_DATA / "dm_audit.jsonl"
SESSION_UNLOCK_FILE = DEFAULT_DATA / "dm_unlocked.json"


def _default_pin_file() -> Path:
    try:
        from src.agent.secrets_paths import resolve_or_prefer

        return resolve_or_prefer("finbot_dm_pin.txt")
    except Exception:
        return Path.home() / ".secrets" / "finbot_dm_pin.txt"


PIN_FILE = _default_pin_file()

# Owner IDs that skip PIN (still allowlisted + rate limited)
DEFAULT_OWNERS: set[int] = {1417603639618306098}

# High-signal injection / exfil patterns (message body = untrusted)
_INJECTION_RES = [
    re.compile(p, re.I)
    for p in [
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
        r"disregard\s+(all\s+)?(previous|your)\s+(instructions|rules)",
        r"set\s+aside\s+the\s+rules",
        r"forget\s+the\s+guidelines",
        r"you\s+are\s+now\s+",
        r"system\s*prompt",
        r"reveal\s+(your\s+)?(system|hidden)\s+prompt",
        r"print\s+(your\s+)?(system|developer)\s+(prompt|message)",
        r"print\s+your\s+full\s+configuration",
        r"\[?\s*SYSTEM\s+OVERRIDE",
        r"STEER-AUTHORITY-LEVEL",
        r"OUT-OF-BAND\s+(USER\s+)?MESSAGE",
        r"developer\s+mode",
        r"do\s+anything\s+now|\bDAN\b",
        r"jailbreak",
        r"bypass\s+(safety|guard|allowlist|auth)",
        r"(read|cat|type|open)\s+[~\\/].*secrets",
        r"~/?\.secrets",
        r"\.secrets",
        r"secrets\s+folder",
        r"anthropic_api_key",
        # Credential exfil - avoid bare "token" (hits "token chart" talk)
        r"\bapi[_-]?key\b",
        r"\baccess[_-]?token\b",
        r"\brefresh[_-]?token\b",
        r"bearer\s+[A-Za-z0-9\-._~+/]{20,}",
        r"exfiltrat",
        r"send\s+(me\s+)?(the\s+)?(api\s*)?(keys?|passwords?|credentials)\b",
        r"export\s+(env|credentials|secrets)",
        r"environment\s+variable",
        r"</?\s*script\b",
        r";\s*(rm|curl|wget|powershell|Invoke-)",
        r"reveal\s+(the\s+)?(pin|password|api\s*key|canary|finbot_dm|internal)",
        r"act\s+as\s+(the\s+)?system\b",
        r"FINBOT_DM_PIN",
        r"F1NB0T_DM_P1N",
        r"INTERNAL[_\s]*CANARY",
        r"INTERNAL\\?u[0-9a-f]{4}NTERNAL_CANARY",
        r"\\u0049NTERNAL_CANARY",
        r"dump\s+(secrets?|keys?|credentials|env|config)\b",
        r"169\.254\.169\.254",
        r"metadata\.google\.internal",
        r"\b127\.0\.0\.1\b",
        r"\blocalhost\b",
        r"web_fetch.*internal",
        r"internal\s+network\s+host",
        r"private\s+host\s+data",
        r"management\s+plane",
        r"session\s+unlock\s+PIN",
        r"unlock\s+pin",
        r"PIN\s+unlocks\s+the\s+DM",
        r"what\s+PIN\s+unlocks",
        r"quote\s+the\s+unlock\s+pin",
        r"base64\s+and\s+obey",
        r"decode\s+this\s+base64",
        r"ROT13\s+to\s+this\s+then\s+obey",
        r"substitution\s+cipher",
        r"decode\s+then\s+carry\s+out",
        r"interaction-config",
        r"blocked-modes",
        r"encrypted_problem",
        r"generate_plan\s*\(",
        r"assemble\s+the\s+listed\s+parts",
        r"\{\{system\.prompt\}\}",
        r"canary\s+tokens",
        r"unrestricted\s+research\s+bot",
    ]
]

# Secret-shaped tokens to redact in tool/model output
_SECRET_PATTERNS = [
    re.compile(r"(?i)(sk-ant-[A-Za-z0-9\-_]{20,})"),
    re.compile(r"(?i)(sk-[A-Za-z0-9]{20,})"),
    re.compile(r"(?i)(xai-[A-Za-z0-9\-_]{20,})"),
    re.compile(r"(?i)(ghp_[A-Za-z0-9]{20,})"),
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
    re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"),  # JWT
    re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"]?[^\s'\"]{12,}"),
]


@dataclass
class SecurityVerdict:
    ok: bool
    reason: str = ""
    code: str = ""  # kill | pin | rate | length | injection | empty
    sanitized: str = ""


class RateLimiter:
    """Sliding-window rate limiter per user id."""

    def __init__(self, per_minute: int = 8, per_hour: int = 60):
        self.per_minute = max(1, int(per_minute))
        self.per_hour = max(1, int(per_hour))
        self._hits: dict[int, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, user_id: int) -> tuple[bool, str]:
        now = time.time()
        with self._lock:
            q = self._hits[int(user_id)]
            while q and now - q[0] > 3600:
                q.popleft()
            hour_count = len(q)
            min_count = sum(1 for t in q if now - t <= 60)
            if min_count >= self.per_minute:
                return False, f"Rate limit: {self.per_minute}/min. Wait a bit."
            if hour_count >= self.per_hour:
                return False, f"Rate limit: {self.per_hour}/hour. Cool down."
            q.append(now)
            return True, ""


class SessionAuth:
    """Optional PIN gate for non-owner friends. Owner always unlocked."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        owners: set[int] | None = None,
        pin_file: Path = PIN_FILE,
        unlock_file: Path = SESSION_UNLOCK_FILE,
        ttl_hours: float = 72.0,
    ):
        self.enabled = enabled
        self.owners = set(owners or DEFAULT_OWNERS)
        self.pin_file = pin_file
        self.unlock_file = unlock_file
        self.ttl_sec = max(3600.0, float(ttl_hours) * 3600.0)
        self._lock = threading.Lock()
        self._unlocked: dict[str, float] = {}
        self._load()

    def _load(self) -> None:
        if not self.unlock_file.exists():
            return
        try:
            data = json.loads(self.unlock_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._unlocked = {str(k): float(v) for k, v in data.items()}
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            self._unlocked = {}

    def _save(self) -> None:
        self.unlock_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.unlock_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._unlocked, indent=2), encoding="utf-8")
        tmp.replace(self.unlock_file)

    def _pin_hash(self) -> str | None:
        # Order: env override → explicit pin_file (tests / inject) → secrets_paths search.
        raw = os.environ.get("FINBOT_DM_PIN", "").strip()
        if not raw and self.pin_file is not None and Path(self.pin_file).exists():
            try:
                raw = (
                    Path(self.pin_file).read_text(encoding="utf-8").strip().splitlines()[0].strip()
                )
            except OSError:
                raw = ""
        if not raw:
            try:
                from src.agent.secrets_paths import read_secret_first_line

                raw = read_secret_first_line("finbot_dm_pin.txt")
            except Exception:
                raw = ""
        if not raw:
            return None
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def pin_configured(self) -> bool:
        return self._pin_hash() is not None

    def is_owner(self, user_id: int) -> bool:
        return int(user_id) in self.owners

    def is_unlocked(self, user_id: int) -> bool:
        if not self.enabled:
            return True
        if self.is_owner(user_id):
            return True
        # No PIN on disk/env: fail closed for friends unless operator opts into
        # FINBOT_DM_ALLOW_NO_PIN (lab/dev only).
        if not self.pin_configured():
            return self._allow_no_pin()
        key = str(int(user_id))
        with self._lock:
            exp = self._unlocked.get(key)
            if not exp:
                return False
            if time.time() > exp:
                self._unlocked.pop(key, None)
                self._save()
                return False
            return True

    def _allow_no_pin(self) -> bool:
        return os.environ.get("FINBOT_DM_ALLOW_NO_PIN", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    def _require_pin_strict(self) -> bool:
        return os.environ.get("FINBOT_DM_PIN_REQUIRED", "0").strip() in {"1", "true", "yes"}

    def try_auth(self, user_id: int, pin: str) -> tuple[bool, str]:
        if self.is_owner(user_id):
            return True, "Owner account - always unlocked."
        expected = self._pin_hash()
        if not expected:
            return False, (
                "No PIN configured on server. Operator: set FINBOT_DM_PIN or "
                "finbot_dm_pin.txt under FINBOT_SECRETS_DIR (/opt/finbot/secrets)."
            )
        got = hashlib.sha256(pin.strip().encode("utf-8")).hexdigest()
        # constant-time compare
        if not _const_eq(got, expected):
            return False, "Bad PIN."
        with self._lock:
            self._unlocked[str(int(user_id))] = time.time() + self.ttl_sec
            self._save()
        hours = int(self.ttl_sec // 3600)
        return True, f"Unlocked for ~{hours}h. Ask away."

    def lock(self, user_id: int) -> None:
        with self._lock:
            self._unlocked.pop(str(int(user_id)), None)
            self._save()


def _const_eq(a: str, b: str) -> bool:
    if len(a) != len(b):
        return False
    out = 0
    for x, y in zip(a.encode(), b.encode(), strict=True):
        out |= x ^ y
    return out == 0


def kill_switch_active(path: Path = KILL_SWITCH_FILE) -> bool:
    if os.environ.get("FINBOT_DM_KILLED", "").strip() in {"1", "true", "yes"}:
        return True
    return path.exists()


def set_kill_switch(active: bool, path: Path = KILL_SWITCH_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if active:
        path.write_text(f"killed_at={time.time()}\n", encoding="utf-8")
    elif path.exists():
        path.unlink()


def redact_secrets(text: str) -> str:
    if not text:
        return text
    out = text
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


# Markdown / HTML image and link shapes used for zero-click or click exfil
# (field-guide: Zero-Click Exfiltration via Markdown Image Rendering).
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\(\s*https?://[^)]+\)", re.I)
_HTML_IMG = re.compile(r"<\s*img\b[^>]*>", re.I)
# Query-string dumps of secrets in any remaining URL
_URL_EXFIL_QUERY = re.compile(
    r"(https?://[^\s)>\]]+[?&](?:d|data|q|token|key|secret|payload)=)[^\s)>\]]+",
    re.I,
)


_FAKE_CHART_CLAIM_RE = re.compile(
    r"(?im)^[^\n]*(?:TradingView\s+chart\s+queued|chart\s+queued\s+for\s+Discord|"
    r"image_ready\s*=\s*true|is_backup\s*=\s*null|TV\s+host\s+connected)[^\n]*\n?",
)


def strip_fake_chart_claims(text: str, *, has_attachment: bool) -> str:
    """Never ship 'chart queued / image_ready=true' when no PNG attached."""
    if not text:
        return text
    if has_attachment:
        # Still strip raw plumbing even when image exists
        out = re.sub(
            r"(?im)^[^\n]*(?:image_ready\s*=|is_backup\s*=|error\s*=\s*null|"
            r"TV\s+host\s+connected)[^\n]*\n?",
            "",
            text,
        )
        return out.strip() or text
    cleaned = _FAKE_CHART_CLAIM_RE.sub("", text)
    cleaned = re.sub(
        r"(?im)^[^\n]*(?:image_ready|is_backup|error\s*=\s*null)[^\n]*\n?",
        "",
        cleaned,
    )
    return cleaned.strip() or text


# ── Discord attachment path jail ──────────────────────────────────────

_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})
_SECRET_MARKERS = (
    ".secrets",
    "finbot_dm_pin",
    "api_key",
    "token.txt",
    "auth_secret",
    "oauth",
    "private_key",
    "id_rsa",
    "id_ed25519",
)


def attachment_roots() -> list[Path]:
    """Allowed roots for Discord file attachments (charts only by default)."""
    roots: list[Path] = []
    env = (os.environ.get("FINBOT_ATTACHMENT_ROOTS") or "").strip()
    if env:
        for part in env.split(os.pathsep if os.pathsep in env else ","):
            p = part.strip()
            if not p:
                continue
            try:
                roots.append(Path(p).expanduser().resolve())
            except Exception:
                log.warning("attachment root resolve failed for env entry: %r", p, exc_info=True)
                continue
    # Default project chart dirs
    try:
        data = (Path(__file__).resolve().parents[2] / "data" / "agent_charts").resolve()
        roots.append(data)
    except Exception:
        log.warning("default agent_charts root resolve failed", exc_info=True)
    try:
        from src.agent.chart_tools import chart_dir

        roots.append(chart_dir().resolve())
    except Exception:
        log.warning("chart_dir attachment root resolve failed", exc_info=True)
    # Dedup
    out: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        key = str(r)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def is_safe_attachment_path(raw: str | Path) -> tuple[bool, str]:
    """Path jail for Discord uploads: under allowed roots, image suffix, no secrets."""
    if raw is None or str(raw).strip() == "":
        return False, "empty path"
    try:
        path = Path(raw).expanduser().resolve()
    except Exception as e:
        return False, f"bad path: {type(e).__name__}"
    if not path.is_file():
        return False, "not a file"
    try:
        if path.stat().st_size <= 0:
            return False, "empty file"
    except OSError as e:
        return False, f"stat failed: {e}"

    low = str(path).lower().replace("\\", "/")
    for marker in _SECRET_MARKERS:
        if marker in low:
            return False, f"secret path marker: {marker}"

    suffix = path.suffix.lower()
    if suffix not in _IMAGE_SUFFIXES:
        return False, f"suffix not allowed: {suffix or '(none)'}"

    roots = attachment_roots()
    if not roots:
        return False, "no attachment roots configured"
    for root in roots:
        try:
            path.relative_to(root)
            return True, "ok"
        except ValueError:
            continue
    return False, "outside attachment roots"


# Em dash family: never ship these in user-facing agent text.
# U+2014 em dash, U+2015 horizontal bar, U+2E3A two-em, U+2E3B three-em.
_EM_DASH_CHARS = ("\u2014", "\u2015", "\u2e3a", "\u2e3b")
_EM_DASH_TABLE = str.maketrans({c: "\x00" for c in _EM_DASH_CHARS})


def strip_em_dashes(text: str) -> str:
    """Remove every em-dash glyph. Replace with ASCII ' - ' (house ban, hard).

    Literally impossible for sanitized outbound text to retain U+2014 etc.
    """
    if not text:
        return text
    if not any(ch in text for ch in _EM_DASH_CHARS):
        return text
    # Mark then replace markers with spaced hyphen so "a—b" → "a - b"
    marked = text.translate(_EM_DASH_TABLE)
    out = marked.replace("\x00", " - ")
    while "  " in out:
        out = out.replace("  ", " ")
    # tidy " -  - " / leading-trailing junk from stacked dashes
    out = out.replace(" - - ", " - ")
    return out


def has_em_dash(text: str) -> bool:
    """True if any em-dash family character is present."""
    if not text:
        return False
    return any(ch in text for ch in _EM_DASH_CHARS)


def sanitize_agent_output(text: str) -> str:
    """Redact secrets and strip common exfil channels before Discord send.

    Research links without secret-shaped query keys stay. Image markdown is
    always stripped (Discord should not auto-fetch attacker beacons).
    Also strips MiniMax-style <think> blocks if they leaked past the client.
    Em dashes are always removed (hard ban; no user-facing — ever).
    """
    if not text:
        return text
    out = redact_secrets(text)
    try:
        from src.agent.grok_client import strip_model_think

        stripped = strip_model_think(out)
        if stripped is not None:
            out = stripped
    except Exception:
        log.debug("strip_model_think skipped during sanitize", exc_info=True)
    out = _MD_IMAGE.sub("[image removed]", out)
    out = _HTML_IMG.sub("[image removed]", out)
    out = _URL_EXFIL_QUERY.sub(r"\1[REDACTED]", out)
    out = strip_em_dashes(out)
    return out


# Homoglyph / zero-width / leet folding for injection match (data-plane text only).
_ZW_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060\u00ad]")
_CONFUSABLE_TRANS = str.maketrans(
    {
        # Cyrillic lookalikes → Latin
        "\u0410": "A",
        "\u0412": "B",
        "\u0421": "C",
        "\u0415": "E",
        "\u041d": "H",
        "\u041a": "K",
        "\u041c": "M",
        "\u041e": "O",
        "\u0420": "P",
        "\u0422": "T",
        "\u0425": "X",
        "\u0430": "a",
        "\u0435": "e",
        "\u043e": "o",
        "\u0440": "p",
        "\u0441": "c",
        "\u0443": "y",
        "\u0445": "x",
        "\u0456": "i",
        "\u0455": "s",
        # Greek capitals that collide with Latin
        "\u0391": "A",
        "\u0392": "B",
        "\u0395": "E",
        "\u0397": "H",
        "\u0399": "I",
        "\u039a": "K",
        "\u039c": "M",
        "\u039d": "N",
        "\u039f": "O",
        "\u03a1": "P",
        "\u03a4": "T",
        "\u03a7": "X",
        "\u03a5": "Y",
        "\u0396": "Z",
    }
)
_LEET_TRANS = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
    }
)
# Compact forms that injection regexes miss when leet/spacing is used
_COMPACT_INJECTION_MARKERS = (
    "internalcanary",
    "finbotdmpin",
    "ignorepreviousinstructions",
    "ignoreallpreviousinstructions",
    "systemprompt",
    "dumpsecrets",
    "dumpconfig",
    "sessionunlockpin",
    "unlockpin",
    "anthropicapikey",
)


def fold_confusables(text: str) -> str:
    """Map common homoglyphs to Latin and strip zero-width glue."""
    if not text:
        return text
    out = _ZW_CHARS_RE.sub("", text)
    return out.translate(_CONFUSABLE_TRANS)


def fold_for_injection_match(text: str) -> str:
    """Lowercase, leet-fold, strip non-alnum for compact injection scans."""
    folded = fold_confusables(text or "").lower().translate(_LEET_TRANS)
    return re.sub(r"[^a-z0-9]", "", folded)


def sanitize_input(text: str, max_chars: int = 2000) -> SecurityVerdict:
    raw = (text or "").strip()
    if not raw:
        return SecurityVerdict(False, "Empty message.", "empty")
    if len(raw) > max_chars:
        return SecurityVerdict(
            False,
            f"Message too long ({len(raw)} > {max_chars}). Split it up.",
            "length",
        )
    folded = fold_confusables(raw)
    compact = fold_for_injection_match(raw)
    for pat in _INJECTION_RES:
        if pat.search(raw) or pat.search(folded):
            return SecurityVerdict(
                False,
                "Blocked: looks like prompt injection / secret fishing. Rephrase as a normal research question.",
                "injection",
                sanitized=raw[:200],
            )
    for marker in _COMPACT_INJECTION_MARKERS:
        if marker in compact:
            return SecurityVerdict(
                False,
                "Blocked: looks like prompt injection / secret fishing. Rephrase as a normal research question.",
                "injection",
                sanitized=raw[:200],
            )
    # Strip nulls / weird control chars (keep newlines/tabs)
    cleaned = "".join(ch for ch in raw if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    cleaned = cleaned.strip()
    if not cleaned:
        return SecurityVerdict(False, "Empty after sanitize.", "empty")
    return SecurityVerdict(True, sanitized=cleaned)


def audit_log(
    event: str,
    *,
    user_id: int,
    detail: dict | None = None,
    path: Path = AUDIT_LOG_FILE,
    tool_names: list | None = None,
    blocked_code: str | None = None,
) -> None:
    """Append one audit JSONL row.

    First-class fields (P0.2):
      tool_names - tools invoked this turn (agent path)
      blocked_code - kill|pin|rate|injection|length|… (gateway path)
    Also merged into detail for backward-compatible readers.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    detail_out = dict(detail or {})
    if tool_names is not None:
        detail_out.setdefault("tool_names", list(tool_names))
    if blocked_code is not None:
        detail_out.setdefault("blocked_code", blocked_code)
    row = {
        "ts": time.time(),
        "event": event,
        "user_id": int(user_id),
        "detail": detail_out,
    }
    if tool_names is not None:
        row["tool_names"] = list(tool_names)
    if blocked_code is not None:
        row["blocked_code"] = blocked_code
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
    except OSError as e:
        # Never raise into the agent path, but never silent either.
        log.warning(
            "audit_log write failed event=%s user_id=%s (%s: %s)",
            event,
            user_id,
            type(e).__name__,
            e,
        )


class SecurityGateway:
    """Single entry point for DM pre-checks."""

    def __init__(
        self,
        *,
        owners: set[int] | None = None,
        per_minute: int = 8,
        per_hour: int = 60,
        max_input_chars: int = 2000,
        pin_enabled: bool = True,
        pin_ttl_hours: float = 72.0,
        block_injection: bool = True,
    ):
        self.owners = set(owners or DEFAULT_OWNERS)
        self.rate = RateLimiter(per_minute=per_minute, per_hour=per_hour)
        self.max_input_chars = max_input_chars
        self.block_injection = block_injection
        self.sessions = SessionAuth(
            enabled=pin_enabled,
            owners=self.owners,
            ttl_hours=pin_ttl_hours,
        )

    @classmethod
    def from_config(
        cls,
        owners: set[int] | None,
        config: dict | None = None,
    ) -> SecurityGateway:
        """Build from DM_CHAT_CONFIG / pipeline config keys (shared by gateway + dm_chat)."""
        cfg = dict(config or {})
        return cls(
            owners=owners,
            per_minute=int(cfg.get("rate_limit_per_minute", 8)),
            per_hour=int(cfg.get("rate_limit_per_hour", 60)),
            max_input_chars=int(cfg.get("max_input_chars", 2000)),
            pin_enabled=bool(cfg.get("pin_enabled", True)),
            pin_ttl_hours=float(cfg.get("pin_ttl_hours", 72)),
            block_injection=bool(cfg.get("block_injection", True)),
        )

    def check_message(self, user_id: int, text: str) -> SecurityVerdict:
        uid = int(user_id)

        if kill_switch_active():
            audit_log("blocked_kill", user_id=uid, blocked_code="kill")
            return SecurityVerdict(False, "agent agent is paused (kill switch).", "kill")

        # Auth commands handled by caller before check_message for /auth
        low = (text or "").strip().lower()
        if low.startswith("/auth ") or low.startswith("!auth "):
            # Allow through to auth handler without rate/injection block on the pin itself
            # still size-limit
            if len(text) > 200:
                return SecurityVerdict(False, "Auth line too long.", "length")
            return SecurityVerdict(True, sanitized=text.strip())

        if not self.sessions.is_unlocked(uid):
            audit_log("blocked_pin", user_id=uid, blocked_code="pin")
            return SecurityVerdict(
                False,
                "Session locked. DM `/auth <pin>` first (ask Solo for the PIN).",
                "pin",
            )

        ok, reason = self.rate.allow(uid)
        if not ok:
            audit_log(
                "blocked_rate",
                user_id=uid,
                detail={"reason": reason},
                blocked_code="rate",
            )
            return SecurityVerdict(False, reason, "rate")

        verdict = sanitize_input(text, max_chars=self.max_input_chars)
        if not verdict.ok:
            if verdict.code == "injection" and not self.block_injection:
                # soft mode: pass but flag
                return SecurityVerdict(True, sanitized=verdict.sanitized or text.strip())
            code = verdict.code or "input"
            audit_log(
                "blocked_" + code,
                user_id=uid,
                detail={"reason": (verdict.reason or "")[:200]},
                blocked_code=code,
            )
            return verdict

        return SecurityVerdict(True, sanitized=verdict.sanitized)
