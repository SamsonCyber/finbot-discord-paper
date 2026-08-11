"""
OpenAI-compatible chat client for the agent agent turns.

Default: **MiniMax** primary, **SuperGrok** fallback.

Provider select (env FINBOT_LLM_PROVIDER):
  minimax (default) | supergrok | grok | xai

Fallback (env FINBOT_LLM_FALLBACK):
  supergrok (default when primary is minimax) | none | off | 0

On MiniMax auth miss or hard HTTP failure (401/402/403/429/5xx), the client
switches to SuperGrok for the rest of the process and retries the call.

MiniMax resolve order:
1. MINIMAX_API_KEY / FINBOT_MINIMAX_API_KEY env
2. secret files: minimax_api_key.txt, MINIMAX_API_KEY.txt
3. Hermes ~/.hermes/.env or %LOCALAPPDATA%/hermes/.env
4. Hermes config.yaml minimax.api_key
5. Hermes credential_pool minimax entries

SuperGrok resolve order:
1. Hermes xai-oauth pool
2. OAuth bundle on disk
3. Hermes auth.json
4. Static JWT secret files / XAI_API_KEY env
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger("equity_research.grok_client")

# SuperGrok (optional)
DEFAULT_BASE_URL = "https://api.x.ai/v1"
DEFAULT_MODEL = "grok-build-0.1"
ENV_MODEL = "FINBOT_GROK_MODEL"
ENV_BASE = "XAI_BASE_URL"
ENV_KEY = "XAI_API_KEY"
ENV_OAUTH = "XAI_OAUTH_TOKEN"
ENV_PROVIDER = "FINBOT_LLM_PROVIDER"
ENV_FALLBACK = "FINBOT_LLM_FALLBACK"

# MiniMax (default)
MINIMAX_BASE_URL = "https://api.minimax.io/v1"
MINIMAX_DEFAULT_MODEL = "MiniMax-M3"
ENV_MINIMAX_KEY = "MINIMAX_API_KEY"
ENV_MINIMAX_KEY_ALT = "FINBOT_MINIMAX_API_KEY"
ENV_MINIMAX_BASE = "MINIMAX_BASE_URL"
ENV_LLM_MODEL = "FINBOT_LLM_MODEL"

# MiniMax M-series sometimes emits chain-of-thought in content
_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"</?think>", re.IGNORECASE)

# HTTP statuses that mean "this provider is dead for now; try fallback"
_FALLBACK_HTTP = frozenset({401, 402, 403, 429, 500, 502, 503, 504})


@dataclass
class GrokCredentials:
    api_key: str  # bearer token; field name is HTTP legacy
    base_url: str
    provider: str  # minimax | supergrok-oauth | supergrok-bearer | xai-oauth


class GrokAuthError(RuntimeError):
    """No usable LLM credentials for the active provider."""


def active_provider() -> str:
    """Return normalized primary provider id: minimax | supergrok."""
    raw = (os.environ.get(ENV_PROVIDER) or "minimax").strip().lower()
    if raw in {"minimax", "mm", "minimax-m3", "minimax-m2", "minimax-oauth"}:
        return "minimax"
    if raw in {"supergrok", "grok", "xai", "xai-oauth", "supergrok-oauth"}:
        return "supergrok"
    # Unknown pin: treat as minimax (current default product path)
    log.warning("unknown FINBOT_LLM_PROVIDER=%r; using minimax", raw)
    return "minimax"


def fallback_provider() -> str | None:
    """Return fallback provider id, or None if disabled.

    Default: SuperGrok when primary is MiniMax. Pin FINBOT_LLM_FALLBACK=none
    to disable. Primary=supergrok has no fallback unless explicitly set.
    """
    raw = (os.environ.get(ENV_FALLBACK) or "").strip().lower()
    if raw in {"none", "off", "0", "false", "no", "disabled"}:
        return None
    if raw in {"supergrok", "grok", "xai", "xai-oauth", "supergrok-oauth"}:
        return "supergrok"
    if raw in {"minimax", "mm"}:
        return "minimax"
    # Default chain: minimax → supergrok
    if active_provider() == "minimax":
        return "supergrok"
    return None


def default_model_for_provider(provider: str | None = None) -> str:
    p = (provider or active_provider()).lower()
    if p == "minimax" or p.startswith("minimax"):
        return (
            os.environ.get(ENV_LLM_MODEL, "").strip()
            or os.environ.get(ENV_MODEL, "").strip()
            or MINIMAX_DEFAULT_MODEL
        )
    return (
        os.environ.get(ENV_MODEL, "").strip()
        or os.environ.get("FINBOT_GROK_FALLBACK_MODEL", "").strip()
        or os.environ.get(ENV_LLM_MODEL, "").strip()
        or DEFAULT_MODEL
    )


def strip_model_think(text: str | None) -> str | None:
    """Remove MiniMax/NIM-style <think>…</think> blocks from assistant text."""
    if text is None:
        return None
    if not text:
        return text
    out = _THINK_RE.sub("", text)
    out = _THINK_OPEN_RE.sub("", out)
    return out.strip()


def _read_secret_file(name: str) -> str:
    """FINBOT_SECRETS_DIR → ~/.secrets/finbot → ~/.secrets (see secrets_paths)."""
    try:
        from src.agent.secrets_paths import read_secret

        return read_secret(name)
    except Exception:
        path = Path.home() / ".secrets" / name
        if not path.exists():
            return ""
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""


def _classify_token(token: str) -> str:
    """Label SuperGrok OAuth JWT vs opaque bearer. Never call it developer API."""
    t = (token or "").strip()
    if not t:
        return "missing"
    # SuperGrok OAuth access tokens are JWTs (eyJ...)
    if t.startswith("eyJ") and t.count(".") >= 2:
        return "supergrok-oauth"
    return "supergrok-bearer"


def _hermes_home() -> Path:
    override = os.environ.get("HERMES_HOME", "").strip()
    if override:
        return Path(override)
    # Windows default used by Hermes
    local = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    return local / "hermes"


def _load_oauth_from_auth_json() -> GrokCredentials | None:
    auth_path = _hermes_home() / "auth.json"
    if not auth_path.exists():
        return None
    try:
        store = json.loads(auth_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(store, dict):
        return None

    # Prefer credential_pool entries marked ok / with access_token
    pool = store.get("credential_pool") or {}
    entries = pool.get("xai-oauth") if isinstance(pool, dict) else None
    if isinstance(entries, list):
        # Prefer last_status ok, then any with token
        ranked = sorted(
            [e for e in entries if isinstance(e, dict)],
            key=lambda e: (
                0 if e.get("last_status") == "ok" else 1,
                -(e.get("last_refresh") or e.get("last_status_at") or 0)
                if isinstance(e.get("last_refresh") or e.get("last_status_at"), (int, float))
                else 0,
            ),
        )
        for entry in ranked:
            token = str(entry.get("access_token") or "").strip()
            if token:
                base = str(entry.get("base_url") or DEFAULT_BASE_URL).strip().rstrip("/")
                return GrokCredentials(api_key=token, base_url=base, provider="xai-oauth")

    providers = store.get("providers") or {}
    xai = providers.get("xai-oauth") if isinstance(providers, dict) else None
    if isinstance(xai, dict):
        tokens = xai.get("tokens") if isinstance(xai.get("tokens"), dict) else {}
        token = str(tokens.get("access_token") or "").strip()
        if token:
            return GrokCredentials(
                api_key=token,
                base_url=DEFAULT_BASE_URL,
                provider="xai-oauth",
            )
    return None


def _resolve_via_hermes(force_refresh: bool = False) -> GrokCredentials | None:
    """
    Use Hermes credential pool when present. Handles OAuth refresh so SuperGrok
    sub tokens stay valid (raw auth.json access_token often goes stale).
    """
    hermes_home = _hermes_home()
    agent_root = hermes_home / "hermes-agent"
    if not agent_root.exists():
        return None
    try:
        import sys

        root = str(agent_root)
        if root not in sys.path:
            sys.path.insert(0, root)
        # Ensure HERMES_HOME for hermes_constants
        os.environ.setdefault("HERMES_HOME", str(hermes_home))
        from tools.xai_http import resolve_xai_http_credentials  # type: ignore

        raw = resolve_xai_http_credentials(force_refresh=force_refresh)
        token = str(raw.get("api_key") or "").strip()
        if not token:
            return None
        return GrokCredentials(
            api_key=token,
            base_url=str(raw.get("base_url") or DEFAULT_BASE_URL).rstrip("/"),
            provider=str(raw.get("provider") or "xai-oauth"),
        )
    except Exception as e:
        # Optional path; fall through to auth.json / static token files.
        log.debug(
            "hermes oauth resolve failed (%s: %s); trying next credential source",
            type(e).__name__,
            e,
        )
        return None


def _jwt_still_alive(token: str, *, skew_seconds: int = 60) -> bool:
    """False only when token is a JWT past exp. Opaque / unparsable → True."""
    t = (token or "").strip()
    if not t:
        return False
    if not (t.startswith("eyJ") and t.count(".") >= 2):
        return True
    try:
        from src.agent.supergrok_refresh import access_token_alive

        return access_token_alive(t, skew_seconds=skew_seconds)
    except Exception:
        # Keep resolve working if refresh helper is unavailable
        return True


def _load_minimax_from_hermes_env() -> str:
    """Read MINIMAX_API_KEY from Hermes .env without importing Hermes."""
    candidates = [
        _hermes_home() / ".env",
        Path.home() / ".hermes" / ".env",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                if k.strip() in {ENV_MINIMAX_KEY, ENV_MINIMAX_KEY_ALT}:
                    val = v.strip().strip('"').strip("'")
                    if val and "PASTE_" not in val:
                        return val
        except OSError:
            continue
    return ""


def _load_minimax_from_hermes_config() -> str:
    """Parse minimax.api_key from Hermes config.yaml (coding-plan sk-cp keys)."""
    candidates = [
        _hermes_home() / "config.yaml",
        Path.home() / ".hermes" / "config.yaml",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        # Prefer sk-cp (token plan) then any sk- under a minimax-ish block
        for pat in (
            r"(?im)^[ \t]*api_key:[ \t]*(sk-cp-[A-Za-z0-9_\-]+)\s*$",
            r"(?im)^[ \t]*api_key:[ \t]*(sk-[A-Za-z0-9_\-]+)\s*$",
        ):
            m = re.search(pat, text)
            if m:
                return m.group(1).strip()
    return ""


def _load_minimax_from_hermes_pool() -> tuple[str, str] | None:
    """Return (token, base_url) from Hermes credential_pool minimax entries."""
    auth_path = _hermes_home() / "auth.json"
    if not auth_path.is_file():
        return None
    try:
        store = json.loads(auth_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(store, dict):
        return None
    pool = store.get("credential_pool") or {}
    if not isinstance(pool, dict):
        return None
    for name in ("minimax", "minimax-oauth", "custom:minimax", "minimax-cn"):
        entries = pool.get(name)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            token = str(
                entry.get("access_token") or entry.get("api_key") or entry.get("token") or ""
            ).strip()
            if not token or "PASTE_" in token:
                continue
            base = str(entry.get("base_url") or MINIMAX_BASE_URL).strip().rstrip("/")
            return token, base or MINIMAX_BASE_URL
    return None


def resolve_minimax_credentials() -> GrokCredentials:
    """Resolve MiniMax API / coding-plan key. Raises GrokAuthError if none.

    Collects candidates and prefers coding-plan keys (sk-cp-…) over prepaid
    sk-api keys. Desktop shells often keep a dead sk-api in MINIMAX_API_KEY
    while Hermes config holds a live sk-cp token plan key.
    """
    base = (
        os.environ.get(ENV_MINIMAX_BASE, "").strip()
        or os.environ.get("HERMES_MINIMAX_BASE_URL", "").strip()
        or MINIMAX_BASE_URL
    ).rstrip("/")

    candidates: list[tuple[str, str]] = []  # (token, base)

    def _add(tok: str, b: str | None = None) -> None:
        t = (tok or "").strip()
        if not t or "PASTE_" in t:
            return
        candidates.append((t, (b or base).rstrip("/")))

    _add(os.environ.get(ENV_MINIMAX_KEY, ""))
    _add(os.environ.get(ENV_MINIMAX_KEY_ALT, ""))
    _add(_read_secret_file("minimax_api_key.txt"))
    _add(_read_secret_file("MINIMAX_API_KEY.txt"))
    _add(_load_minimax_from_hermes_env())
    _add(_load_minimax_from_hermes_config())
    pooled = _load_minimax_from_hermes_pool()
    if pooled:
        _add(pooled[0], pooled[1])

    if not candidates:
        raise GrokAuthError(
            "No MiniMax credentials. Set MINIMAX_API_KEY, or place coding-plan key in "
            "FINBOT_SECRETS_DIR/minimax_api_key.txt (sk-cp-…), or configure Hermes "
            "minimax.api_key / MINIMAX_API_KEY in hermes .env."
        )

    # Prefer token-plan / coding-plan keys
    def _rank(item: tuple[str, str]) -> tuple[int, int]:
        tok, _ = item
        if tok.startswith("sk-cp-"):
            return (0, -len(tok))
        if tok.startswith("sk-api-"):
            return (2, -len(tok))
        return (1, -len(tok))

    # de-dupe preserving best rank
    best: dict[str, tuple[str, str]] = {}
    for tok, b in sorted(candidates, key=_rank):
        if tok not in best:
            best[tok] = (tok, b)
    ranked = sorted(best.values(), key=_rank)
    token, use_base = ranked[0]
    return GrokCredentials(api_key=token, base_url=use_base, provider="minimax")


def resolve_supergrok_credentials(*, force_refresh: bool = False) -> GrokCredentials:
    """Resolve SuperGrok subscription OAuth bearer. Raises GrokAuthError if none.

    Explicit env tokens (XAI_OAUTH_TOKEN / XAI_API_KEY) win when set so tests
    and ops overrides are not shadowed by a dead on-disk bundle.
    Never returns a JWT that is already past exp.
    """
    base = (
        os.environ.get(ENV_BASE, "").strip()
        or os.environ.get("HERMES_XAI_BASE_URL", "").strip()
        or DEFAULT_BASE_URL
    ).rstrip("/")

    def _accept(token: str, provider: str, token_base: str | None = None) -> GrokCredentials | None:
        t = (token or "").strip()
        if not t or "PASTE_" in t:
            return None
        if not _jwt_still_alive(t, skew_seconds=0):
            log.warning(
                "skipping expired SuperGrok JWT from %s (re-auth required)",
                provider,
            )
            return None
        return GrokCredentials(
            api_key=t,
            base_url=(token_base or base).rstrip("/"),
            provider=provider,
        )

    # 0) Explicit env override first (tests + ops pin). Alive JWT only.
    env_token = os.environ.get(ENV_OAUTH, "").strip() or os.environ.get(ENV_KEY, "").strip()
    if env_token:
        creds = _accept(env_token, _classify_token(env_token), base)
        if creds:
            return creds

    # 1) Hermes SuperGrok OAuth pool (refresh-capable) - preferred on any host
    hermes_creds = _resolve_via_hermes(force_refresh=force_refresh)
    if hermes_creds and hermes_creds.api_key:
        accepted = _accept(
            hermes_creds.api_key,
            "supergrok-oauth",
            hermes_creds.base_url if hermes_creds.base_url else base,
        )
        if accepted:
            if base and base != DEFAULT_BASE_URL:
                accepted.base_url = base
            return accepted

    # 2) CT / standalone OAuth bundle (refresh_token on disk, no Hermes install)
    try:
        from src.agent.supergrok_refresh import ensure_fresh_access_token, load_bundle

        bundled = ensure_fresh_access_token(force=force_refresh)
        if bundled:
            b = load_bundle() or {}
            bbase = str(b.get("base_url") or base).rstrip("/")
            accepted = _accept(bundled, "supergrok-oauth", bbase or base)
            if accepted:
                return accepted
    except Exception as e:
        # Optional path; fall through to auth.json / static token files
        log.debug(
            "supergrok bundle resolve failed (%s: %s); trying next credential source",
            type(e).__name__,
            e,
        )

    # 3) Raw Hermes auth.json snapshot
    oauth = _load_oauth_from_auth_json()
    if oauth and oauth.api_key:
        accepted = _accept(
            oauth.api_key,
            "supergrok-oauth",
            oauth.base_url if oauth.base_url else base,
        )
        if accepted:
            if base and base != DEFAULT_BASE_URL:
                accepted.base_url = base
            return accepted

    # 4) SuperGrok OAuth access token on disk (static JWT, dies ~6h).
    token = (
        _read_secret_file("xai_oauth_token.txt")
        or _read_secret_file("xai_api_key.txt")
        or _read_secret_file("grok_api_key.txt")
    )
    if token:
        accepted = _accept(token, _classify_token(token), base)
        if accepted:
            return accepted

    raise GrokAuthError(
        "No SuperGrok subscription credentials. Access JWT is missing or expired "
        "and refresh failed (often invalid_grant / revoked). Re-install "
        "xai_oauth_bundle.json via scripts/install_supergrok_oauth_bundle.py, or "
        "place a fresh OAuth access token under FINBOT_SECRETS_DIR / "
        "~/.secrets/xai_api_key.txt, or use Hermes xai-oauth. This stack does not "
        "use the paid xAI developer API product."
    )


def resolve_grok_credentials(
    *,
    force_refresh: bool = False,
    provider: str | None = None,
    allow_fallback: bool = True,
) -> GrokCredentials:
    """Resolve credentials for the primary LLM provider (default: MiniMax).

    When primary is MiniMax and credentials are missing, falls back to SuperGrok
    unless allow_fallback=False or FINBOT_LLM_FALLBACK=none.
    """
    primary = (provider or active_provider()).lower()
    if primary.startswith("minimax"):
        try:
            return resolve_minimax_credentials()
        except GrokAuthError as e:
            fb = fallback_provider() if allow_fallback else None
            if fb == "supergrok":
                log.warning(
                    "MiniMax credentials unavailable (%s); falling back to SuperGrok",
                    e,
                )
                return resolve_supergrok_credentials(force_refresh=force_refresh)
            raise
    return resolve_supergrok_credentials(force_refresh=force_refresh)


def has_grok_credentials() -> bool:
    try:
        resolve_grok_credentials()
        return True
    except GrokAuthError:
        return False


class GrokClient:
    """
    Thin OpenAI-compatible chat client.

    Default: MiniMax primary, SuperGrok fallback on auth/HTTP hard failures.
    """

    def __init__(
        self,
        model: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        credentials: GrokCredentials | None = None,
    ):
        self._creds = credentials
        prov = ""
        if credentials and credentials.provider:
            prov = str(credentials.provider).lower()
        if not prov:
            prov = active_provider()
        is_minimax = prov.startswith("minimax")

        default_model = default_model_for_provider("minimax" if is_minimax else "supergrok")
        # Primary model (config/env). Fallback model is computed on switch.
        self._primary_model = (
            model
            or os.environ.get(ENV_LLM_MODEL, "").strip()
            or os.environ.get(ENV_MODEL, "").strip()
            or os.environ.get("LLM_MODEL", "").strip()
            or default_model
        )
        self.model = self._primary_model
        # Hard reject accidental Anthropic/OpenAI model names (not MiniMax/Grok)
        banned = ("claude", "gpt-", "o1-", "o3-", "gemini", "sonnet", "haiku", "opus")
        low = self.model.lower()
        if any(b in low for b in banned):
            self.model = default_model
            self._primary_model = default_model
        # SuperGrok path: force Grok-family model ids
        if not is_minimax and not low.startswith("grok") and "minimax" not in low:
            if any(b in low for b in banned) or not low:
                self.model = DEFAULT_MODEL
                self._primary_model = DEFAULT_MODEL

        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self._last_error: str | None = None
        self._using_fallback = False
        # Reuse one HTTP client across multi-round agent turns (TLS + pool).
        self._http: httpx.Client | None = None
        self._http_lock = threading.Lock()

    @property
    def available(self) -> bool:
        if self._creds and self._creds.api_key:
            return True
        return has_grok_credentials()

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def _creds_or_resolve(self) -> GrokCredentials:
        if self._creds and self._creds.api_key:
            return self._creds
        self._creds = resolve_grok_credentials()
        if str(self._creds.provider).lower().startswith("supergrok") or self._creds.provider in {
            "xai-oauth",
            "supergrok-oauth",
            "supergrok-bearer",
        }:
            # Resolved straight to SuperGrok (MiniMax missing at construct)
            if active_provider() == "minimax" and not str(self._primary_model).lower().startswith(
                "grok"
            ):
                self._using_fallback = True
                self.model = default_model_for_provider("supergrok")
        return self._creds

    def _activate_supergrok_fallback(self, *, force_refresh: bool = True) -> GrokCredentials:
        """Switch client sticky to SuperGrok. Raises GrokAuthError if unavailable."""
        fb = fallback_provider()
        if fb != "supergrok":
            raise GrokAuthError("SuperGrok fallback disabled")
        creds = resolve_supergrok_credentials(force_refresh=force_refresh)
        self._creds = creds
        self._using_fallback = True
        self.model = default_model_for_provider("supergrok")
        log.warning(
            "LLM fallback active: MiniMax → SuperGrok model=%s",
            self.model,
        )
        return creds

    def _get_http(self) -> httpx.Client:
        with self._http_lock:
            if self._http is None or self._http.is_closed:
                self._http = httpx.Client(
                    timeout=self.timeout,
                    headers={"User-Agent": "equity-research-agent-ResearchAgent/1.0"},
                )
            return self._http

    def close(self) -> None:
        with self._http_lock:
            if self._http is not None and not self._http.is_closed:
                try:
                    self._http.close()
                except Exception:
                    log.debug("httpx client close failed", exc_info=True)
            self._http = None

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
        tool_choice: str | dict[str, Any] = "auto",
    ) -> dict[str, Any]:
        """
        Call chat.completions. Returns the full message dict from choices[0].message:
            {role, content, tool_calls?}
        Raises GrokAuthError or httpx.HTTPError on hard failure.

        MiniMax primary: on hard HTTP failure, one SuperGrok fallback attempt.
        """
        creds = self._creds_or_resolve()
        last_exc: Exception | None = None
        # Extra attempt slot when fallback is available (primary retries + 1 fallback)
        total_attempts = self.max_retries + 1
        fallback_tried = self._using_fallback

        for attempt in range(total_attempts + (0 if fallback_tried else 1)):
            is_minimax = str(creds.provider or "").lower().startswith("minimax")
            base = creds.base_url.rstrip("/")
            url = f"{base}/chat/completions"
            headers = {
                "Authorization": f"Bearer {creds.api_key}",
                "Content-Type": "application/json",
                "User-Agent": "equity-research-agent-ResearchAgent/1.0",
            }
            body: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if tools:
                body["tools"] = tools
                body["tool_choice"] = tool_choice

            try:
                client = self._get_http()
                resp = client.post(url, headers=headers, json=body)

                # SuperGrok OAuth refresh on 401/403
                if resp.status_code in (401, 403) and not is_minimax and attempt < total_attempts:
                    self._creds = None
                    try:
                        creds = resolve_supergrok_credentials(force_refresh=True)
                        self._creds = creds
                    except GrokAuthError as e:
                        self._last_error = str(e)
                        # If we somehow were not on fallback path, still raise
                        raise
                    time.sleep(0.4)
                    continue

                # MiniMax hard fail → SuperGrok once
                if (
                    is_minimax
                    and not fallback_tried
                    and resp.status_code in _FALLBACK_HTTP
                    and fallback_provider() == "supergrok"
                ):
                    self._last_error = f"HTTP {resp.status_code}: {resp.text[:400]}"
                    log.warning(
                        "MiniMax chat HTTP %s; trying SuperGrok fallback",
                        resp.status_code,
                    )
                    try:
                        creds = self._activate_supergrok_fallback(force_refresh=True)
                        fallback_tried = True
                        time.sleep(0.3)
                        continue
                    except GrokAuthError as e:
                        log.error("SuperGrok fallback unavailable: %s", e)
                        # fall through to raise MiniMax error

                if resp.status_code >= 400:
                    self._last_error = f"HTTP {resp.status_code}: {resp.text[:400]}"
                    resp.raise_for_status()
                data = resp.json()
                choice = data["choices"][0]["message"]
                content = choice.get("content")
                if is_minimax:
                    content = strip_model_think(content)
                return {
                    "role": choice.get("role", "assistant"),
                    "content": content,
                    "tool_calls": choice.get("tool_calls"),
                    "raw": data,
                    "provider": creds.provider,
                    "model": self.model,
                }
            except GrokAuthError:
                raise
            except Exception as exc:
                last_exc = exc
                self._last_error = str(exc)
                # Network / transport error on MiniMax → try SuperGrok
                if (
                    is_minimax
                    and not fallback_tried
                    and fallback_provider() == "supergrok"
                    and not isinstance(exc, httpx.HTTPStatusError)
                ):
                    log.warning(
                        "MiniMax chat error %s: %s; trying SuperGrok fallback",
                        type(exc).__name__,
                        exc,
                    )
                    try:
                        creds = self._activate_supergrok_fallback(force_refresh=True)
                        fallback_tried = True
                        time.sleep(0.3)
                        continue
                    except GrokAuthError:
                        pass
                # MiniMax HTTPStatusError already handled above; still try fallback
                if (
                    is_minimax
                    and not fallback_tried
                    and fallback_provider() == "supergrok"
                    and isinstance(exc, httpx.HTTPStatusError)
                    and exc.response is not None
                    and exc.response.status_code in _FALLBACK_HTTP
                ):
                    try:
                        creds = self._activate_supergrok_fallback(force_refresh=True)
                        fallback_tried = True
                        time.sleep(0.3)
                        continue
                    except GrokAuthError:
                        pass
                if attempt < total_attempts - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def simple_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> str | None:
        """Single-turn convenience. Returns text or None on failure."""
        try:
            msg = self.chat(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return msg.get("content")
        except Exception as e:
            log.debug(
                "simple chat failed (%s: %s)",
                type(e).__name__,
                e,
            )
            return None
