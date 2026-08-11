#!/usr/bin/env python3
"""Diagnose SuperGrok OAuth secrets on a FinBot host (no secrets printed)."""
from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path

SECRETS = Path(os.environ.get("FINBOT_SECRETS_DIR") or "/opt/finbot/secrets")
CANDIDATES = [
    SECRETS / "xai_oauth_bundle.json",
    SECRETS / "xai_api_key.txt",
    SECRETS / "xai_oauth_token.txt",
    SECRETS / "x_bearer_token.txt",
    Path.home() / ".secrets" / "xai_oauth_bundle.json",
    Path.home() / ".secrets" / "xai_api_key.txt",
    Path.home() / ".secrets" / "x_bearer_token.txt",
    Path("/root/.secrets/xai_oauth_bundle.json"),
    Path("/root/.secrets/xai_api_key.txt"),
]


def jwt_exp(token: str) -> tuple[float | None, float | None]:
    if not token or token.count(".") != 2:
        return None, None
    try:
        payload = token.split(".")[1] + "=="
        body = json.loads(base64.urlsafe_b64decode(payload))
        exp = body.get("exp")
        if exp is None:
            return None, None
        return float(exp), float(exp) - time.time()
    except Exception:
        return None, None


def inspect_bundle(path: Path) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    print(f"FILE {path} size={path.stat().st_size} mtime={path.stat().st_mtime}")
    if not isinstance(d, dict):
        print("  not a dict")
        return
    print(f"  top_keys={sorted(d.keys())}")
    access = (
        d.get("access_token")
        or d.get("accessToken")
        or (d.get("tokens") or {}).get("access_token")
        if isinstance(d.get("tokens"), dict)
        else None
    )
    refresh = d.get("refresh_token") or d.get("refreshToken")
    client_id = d.get("client_id") or d.get("clientId")
    if isinstance(d.get("providers"), dict):
        for pk, pv in d["providers"].items():
            if not isinstance(pv, dict):
                continue
            if "xai" not in str(pk).lower() and "grok" not in str(pk).lower():
                continue
            print(f"  provider={pk} keys={sorted(pv.keys())}")
            access = access or pv.get("access_token") or pv.get("accessToken")
            refresh = refresh or pv.get("refresh_token") or pv.get("refreshToken")
            client_id = client_id or pv.get("client_id")
            for k in ("expires_at", "expiry", "updated_at", "token_type", "scope"):
                if k in pv:
                    print(f"    {k}={pv[k]!r}")
    print(f"  has_access={bool(access)} has_refresh={bool(refresh)} client_id={client_id!r}")
    exp, left = jwt_exp(str(access or ""))
    print(f"  access_jwt_exp={exp} seconds_left={left}")
    if refresh:
        print(f"  refresh_len={len(str(refresh))} refresh_prefix={str(refresh)[:8]}...")


def main() -> int:
    print(f"FINBOT_SECRETS_DIR={SECRETS}")
    print(f"exists_secrets_dir={SECRETS.is_dir()}")
    if SECRETS.is_dir():
        print("secrets_listing:", sorted(p.name for p in SECRETS.iterdir()))
    seen = set()
    for p in CANDIDATES:
        rp = p.resolve() if p.exists() else p
        if str(rp) in seen:
            continue
        if not p.exists():
            print(f"MISSING {p}")
            continue
        seen.add(str(rp))
        if p.suffix == ".json":
            try:
                inspect_bundle(p)
            except Exception as e:
                print(f"BAD_JSON {p}: {type(e).__name__}: {e}")
        else:
            t = p.read_text(encoding="utf-8").strip()
            exp, left = jwt_exp(t)
            print(
                f"FILE {p} size={p.stat().st_size} len={len(t)} "
                f"jwt_exp={exp} seconds_left={left} prefix={t[:10]}..."
            )

    # Live resolve via grok_client if importable
    sys.path.insert(0, "/opt/market-maker-sim")
    os.chdir("/opt/market-maker-sim")
    try:
        from src.agent.grok_client import (
            GrokAuthError,
            resolve_supergrok_credentials,
        )

        try:
            creds = resolve_supergrok_credentials(force_refresh=False)
            exp, left = jwt_exp(creds.api_key)
            print(
                f"RESOLVE_OK provider={getattr(creds, 'provider', None)} "
                f"seconds_left={left}"
            )
        except GrokAuthError as e:
            print(f"RESOLVE_AUTH_FAIL {e}")
        except Exception as e:
            print(f"RESOLVE_ERR {type(e).__name__}: {e}")

        try:
            creds = resolve_supergrok_credentials(force_refresh=True)
            exp, left = jwt_exp(creds.api_key)
            print(
                f"REFRESH_OK provider={getattr(creds, 'provider', None)} "
                f"seconds_left={left}"
            )
        except GrokAuthError as e:
            print(f"REFRESH_AUTH_FAIL {e}")
        except Exception as e:
            print(f"REFRESH_ERR {type(e).__name__}: {e}")
    except Exception as e:
        print(f"IMPORT_FAIL {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
