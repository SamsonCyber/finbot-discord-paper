"""SuperGrok OAuth access-token refresh without full Hermes install.

xAI SuperGrok access JWTs last ~6 hours. CT only had a static snapshot.
This module stores {access_token, refresh_token, client_id, ...} and can
mint a new access_token via auth.x.ai token endpoint.

Never log tokens. Bundle file mode 0600 recommended on CT.

Env / files:
  FINBOT_SECRETS_DIR / ~/.secrets / /root/.secrets
  xai_oauth_bundle.json   primary (access + refresh + client_id)
  xai_api_key.txt         written access_token for back-compat readers
"""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger("equity_research.supergrok_refresh")

XAI_CLIENT_ID_DEFAULT = "b1a00492-073a-47ea-816f-4c329264a828"
XAI_TOKEN_ENDPOINT = "https://auth.x.ai/oauth2/token"
XAI_DISCOVERY = "https://auth.x.ai/.well-known/openid-configuration"
BUNDLE_NAME = "xai_oauth_bundle.json"
ACCESS_FILE_NAMES = ("xai_api_key.txt", "xai_oauth_token.txt")

# Refresh when less than this many seconds remain (1 hour of 6h token)
DEFAULT_SKEW_SECONDS = 3600

_lock = threading.Lock()
_token_endpoint_cache: str | None = None


def _secrets_dirs() -> list[Path]:
    dirs: list[Path] = []
    try:
        from src.agent.secrets_paths import prefer_secrets_dir

        dirs.append(prefer_secrets_dir())
    except Exception as e:
        # Optional helper; still use FINBOT_SECRETS_DIR / ~/.secrets below
        log.debug(
            "prefer_secrets_dir unavailable (%s: %s); using env/home paths",
            type(e).__name__,
            e,
        )
    env = (os.environ.get("FINBOT_SECRETS_DIR") or "").strip()
    if env:
        dirs.append(Path(env))
    dirs.append(Path.home() / ".secrets")
    # de-dupe preserve order
    out: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        key = str(d.resolve()) if d.exists() else str(d)
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def bundle_path() -> Path | None:
    for d in _secrets_dirs():
        p = d / BUNDLE_NAME
        if p.is_file():
            return p
    # default write location
    for d in _secrets_dirs():
        try:
            d.mkdir(parents=True, exist_ok=True)
            return d / BUNDLE_NAME
        except OSError:
            continue
    return Path.home() / ".secrets" / BUNDLE_NAME


def access_token_path() -> Path | None:
    for d in _secrets_dirs():
        for name in ACCESS_FILE_NAMES:
            p = d / name
            if p.is_file():
                return p
    d0 = _secrets_dirs()[0] if _secrets_dirs() else Path.home() / ".secrets"
    try:
        d0.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return d0 / "xai_api_key.txt"


def jwt_exp(access_token: str) -> float | None:
    try:
        parts = (access_token or "").split(".")
        if len(parts) < 2:
            return None
        pad = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(pad.encode()))
        exp = payload.get("exp")
        return float(exp) if exp is not None else None
    except Exception:
        return None


def access_token_expiring(
    access_token: str,
    *,
    skew_seconds: int = DEFAULT_SKEW_SECONDS,
) -> bool:
    exp = jwt_exp(access_token)
    if exp is None:
        return True  # unknown: treat as needs refresh when we have refresh_token
    return time.time() >= (exp - max(0, int(skew_seconds)))


def _token_endpoint() -> str:
    global _token_endpoint_cache
    if _token_endpoint_cache:
        return _token_endpoint_cache
    try:
        with httpx.Client(timeout=15.0) as client:
            r = client.get(XAI_DISCOVERY)
            r.raise_for_status()
            data = r.json()
        ep = str(data.get("token_endpoint") or "").strip()
        if ep.startswith("https://") and "x.ai" in ep:
            _token_endpoint_cache = ep
            return ep
    except Exception as e:
        log.warning("xAI OIDC discovery failed, using default token endpoint: %s", e)
    _token_endpoint_cache = XAI_TOKEN_ENDPOINT
    return XAI_TOKEN_ENDPOINT


def load_bundle(path: Path | None = None) -> dict[str, Any] | None:
    p = path or bundle_path()
    if not p or not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        log.error("oauth bundle unreadable path=%s err=%s", p, e)
        return None
    if not isinstance(data, dict):
        return None
    return data


def save_bundle(data: dict[str, Any], path: Path | None = None) -> Path:
    p = path or bundle_path()
    if p is None:
        raise RuntimeError("no secrets dir for oauth bundle")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass
    # Mirror access token for legacy readers
    access = str(data.get("access_token") or "").strip()
    if access:
        ap = access_token_path()
        if ap:
            ap.write_text(access + "\n", encoding="utf-8")
            try:
                os.chmod(ap, 0o600)
            except OSError:
                pass
    log.info(
        "saved SuperGrok oauth bundle path=%s has_refresh=%s",
        p,
        bool(data.get("refresh_token")),
    )
    return p


def refresh_access_token(
    refresh_token: str,
    *,
    client_id: str | None = None,
    token_endpoint: str | None = None,
    timeout: float = 25.0,
) -> dict[str, Any]:
    """Call xAI token endpoint. Returns {access_token, refresh_token?, expires_in?}."""
    rt = (refresh_token or "").strip()
    if not rt:
        raise RuntimeError("missing refresh_token")
    cid = (client_id or XAI_CLIENT_ID_DEFAULT).strip() or XAI_CLIENT_ID_DEFAULT
    endpoint = (token_endpoint or "").strip() or _token_endpoint()
    if not endpoint.startswith("https://") or "x.ai" not in endpoint:
        raise RuntimeError(f"refusing non-xAI token endpoint: {endpoint}")

    log.info("SuperGrok OAuth refresh start endpoint=%s", endpoint)
    t0 = time.monotonic()
    with httpx.Client(timeout=timeout, headers={"Accept": "application/json"}) as client:
        resp = client.post(
            endpoint,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data={
                "grant_type": "refresh_token",
                "client_id": cid,
                "refresh_token": rt,
            },
        )
    elapsed = round(time.monotonic() - t0, 2)
    if resp.status_code != 200:
        detail = (resp.text or "")[:300]
        log.error(
            "SuperGrok OAuth refresh failed status=%s elapsed_s=%s detail=%s",
            resp.status_code,
            elapsed,
            detail,
        )
        raise RuntimeError(f"oauth refresh HTTP {resp.status_code}: {detail}")

    payload = resp.json()
    if not isinstance(payload, dict):
        raise RuntimeError("oauth refresh response not object")
    access = str(payload.get("access_token") or "").strip()
    if not access:
        raise RuntimeError("oauth refresh missing access_token")
    out = {
        "access_token": access,
        "refresh_token": str(payload.get("refresh_token") or rt).strip(),
        "expires_in": payload.get("expires_in"),
        "token_type": str(payload.get("token_type") or "Bearer"),
        "client_id": cid,
        "token_endpoint": endpoint,
        "last_refresh": time.time(),
    }
    exp = jwt_exp(access)
    if exp:
        out["expires_at"] = exp
    log.info(
        "SuperGrok OAuth refresh ok elapsed_s=%s expires_in=%s",
        elapsed,
        payload.get("expires_in"),
    )
    return out


def access_token_alive(access_token: str, *, skew_seconds: int = 60) -> bool:
    """True if JWT is still before exp (minus skew). Opaque tokens always True."""
    t = (access_token or "").strip()
    if not t:
        return False
    if not (t.startswith("eyJ") and t.count(".") >= 2):
        return True
    exp = jwt_exp(t)
    if exp is None:
        return True
    return time.time() < (float(exp) - max(0, int(skew_seconds)))


def ensure_fresh_access_token(
    *,
    force: bool = False,
    skew_seconds: int = DEFAULT_SKEW_SECONDS,
) -> str | None:
    """
    Return a usable access token, refreshing if needed.
    Returns None if no usable token can be obtained.

    Never returns a JWT that is already past exp. A revoked refresh + dead
    access used to look "authenticated" and caused silent 401 loops.
    """
    with _lock:
        bundle = load_bundle()
        if not bundle:
            return None
        access = str(bundle.get("access_token") or "").strip()
        refresh = str(bundle.get("refresh_token") or "").strip()
        if not refresh:
            # Static access only: hand back only if still alive
            if access and access_token_alive(access, skew_seconds=0):
                return access
            return None

        need = force or (not access) or access_token_expiring(access, skew_seconds=skew_seconds)
        if not need:
            return access

        # Avoid hammering auth.x.ai after a hard revoke until re-install.
        last_err = str(bundle.get("last_refresh_error") or "")
        last_err_at = float(bundle.get("last_refresh_error_at") or 0.0)
        revoke_cooldown = 3600.0
        if (
            not force
            and "invalid_grant" in last_err
            and last_err_at > 0
            and (time.time() - last_err_at) < revoke_cooldown
        ):
            if access and access_token_alive(access, skew_seconds=0):
                return access
            log.error("SuperGrok refresh still revoked (cooldown); re-install oauth bundle")
            return None

        try:
            updated = refresh_access_token(
                refresh,
                client_id=str(bundle.get("client_id") or XAI_CLIENT_ID_DEFAULT),
                token_endpoint=str(bundle.get("token_endpoint") or "") or None,
            )
        except Exception as e:
            log.error("ensure_fresh refresh failed: %s", e)
            # Persist hard revoke so we stop thrashing the token endpoint.
            err_s = str(e)[:300]
            try:
                bad = dict(bundle)
                bad["last_refresh_error"] = err_s
                bad["last_refresh_error_at"] = time.time()
                save_bundle(bad)
            except Exception as save_e:
                log.debug("could not persist refresh error: %s", save_e)
            # Only return access if it is still inside its life.
            if access and access_token_alive(access, skew_seconds=0):
                return access
            return None

        merged = dict(bundle)
        merged.update(updated)
        merged.pop("last_refresh_error", None)
        merged.pop("last_refresh_error_at", None)
        save_bundle(merged)
        out = str(merged.get("access_token") or "").strip() or None
        if out and not access_token_alive(out, skew_seconds=0):
            log.error("refresh returned already-expired access token")
            return None
        return out


def install_bundle_from_grok_auth(
    grok_auth: Path | None = None,
    *,
    write: bool = True,
    refresh: bool = True,
) -> dict[str, Any] | None:
    """Install SuperGrok OAuth from Grok Build ``~/.grok/auth.json``.

    Grok Build often keeps a live refresh_token after Hermes/CT snapshots
    have been revoked (``invalid_grant``). Use this as the re-seed path.
    """
    path = grok_auth or (Path.home() / ".grok" / "auth.json")
    if not path.is_file():
        log.warning("Grok Build auth.json missing: %s", path)
        return None
    try:
        store = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        log.error("grok auth.json read failed: %s", e)
        return None
    if not isinstance(store, dict):
        return None

    refresh_tok = ""
    access = ""
    client_id = XAI_CLIENT_ID_DEFAULT
    for _key, val in store.items():
        if not isinstance(val, dict):
            continue
        rt = str(val.get("refresh_token") or "").strip()
        if not rt:
            continue
        refresh_tok = rt
        access = str(val.get("access_token") or "").strip()
        client_id = (
            str(val.get("oidc_client_id") or val.get("client_id") or client_id).strip()
            or XAI_CLIENT_ID_DEFAULT
        )
        break
    if not refresh_tok:
        log.error("no refresh_token in Grok Build auth.json")
        return None

    bundle: dict[str, Any] = {
        "access_token": access,
        "refresh_token": refresh_tok,
        "client_id": client_id,
        "base_url": "https://api.x.ai/v1",
        "token_endpoint": XAI_TOKEN_ENDPOINT,
        "source": "grok_build_auth.json",
        "installed_at": time.time(),
    }
    if refresh:
        try:
            updated = refresh_access_token(refresh_tok, client_id=client_id)
            bundle.update(updated)
            bundle.pop("last_refresh_error", None)
            bundle.pop("last_refresh_error_at", None)
        except Exception as e:
            log.error("Grok Build refresh failed during install: %s", e)
            # Still write refresh so a later keep-alive can retry
            bundle["last_refresh_error"] = str(e)[:300]
            bundle["last_refresh_error_at"] = time.time()
    if access and not bundle.get("expires_at"):
        exp = jwt_exp(str(bundle.get("access_token") or access))
        if exp:
            bundle["expires_at"] = exp
    if write:
        save_bundle(bundle)
    return bundle


def install_bundle_from_hermes_auth(
    auth_json: Path | None = None,
    *,
    write: bool = True,
) -> dict[str, Any] | None:
    """Extract xai-oauth pool entry from Hermes auth.json into our bundle."""
    if auth_json is None:
        local = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        auth_json = local / "hermes" / "auth.json"
    if not auth_json.is_file():
        log.warning("Hermes auth.json missing: %s", auth_json)
        return None
    try:
        store = json.loads(auth_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        log.error("auth.json read failed: %s", e)
        return None

    refresh = ""
    access = ""
    base_url = "https://api.x.ai/v1"
    client_id = XAI_CLIENT_ID_DEFAULT

    pool = (store.get("credential_pool") or {}).get("xai-oauth")
    if isinstance(pool, list):
        for entry in pool:
            if not isinstance(entry, dict):
                continue
            rt = str(entry.get("refresh_token") or "").strip()
            at = str(entry.get("access_token") or "").strip()
            if rt:
                refresh = rt
                access = at
                if entry.get("base_url"):
                    base_url = str(entry["base_url"]).rstrip("/")
                break

    prov = (store.get("providers") or {}).get("xai-oauth")
    if isinstance(prov, dict):
        if prov.get("client_id"):
            client_id = str(prov["client_id"]).strip() or client_id
        tokens = prov.get("tokens") if isinstance(prov.get("tokens"), dict) else {}
        if not access and tokens.get("access_token"):
            access = str(tokens["access_token"]).strip()
        if not refresh and tokens.get("refresh_token"):
            refresh = str(tokens["refresh_token"]).strip()

    if not refresh:
        log.error("no xai-oauth refresh_token in Hermes auth.json")
        return None

    bundle = {
        "access_token": access,
        "refresh_token": refresh,
        "client_id": client_id,
        "base_url": base_url,
        "token_endpoint": XAI_TOKEN_ENDPOINT,
        "source": "hermes_auth.json",
        "installed_at": time.time(),
    }
    if access:
        exp = jwt_exp(access)
        if exp:
            bundle["expires_at"] = exp
    if write:
        save_bundle(bundle)
    return bundle
