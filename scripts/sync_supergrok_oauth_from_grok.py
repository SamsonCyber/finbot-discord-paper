#!/usr/bin/env python3
"""Refresh SuperGrok OAuth from Grok Build (~/.grok/auth.json) and install bundles.

Why: Hermes/CT xai_oauth_bundle often holds a revoked refresh_token while
Grok Build's OIDC refresh in ~/.grok/auth.json still works. Access JWTs die
~6h; without a working refresh, X/social tape goes offline.

Usage (desktop):
  py -3 scripts/sync_supergrok_oauth_from_grok.py
  py -3 scripts/sync_supergrok_oauth_from_grok.py --push-ct   # scp to CT200

Never prints tokens.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

CLIENT_ID_DEFAULT = "b1a00492-073a-47ea-816f-4c329264a828"
TOKEN_ENDPOINT = "https://auth.x.ai/oauth2/token"
GROK_AUTH = Path.home() / ".grok" / "auth.json"
HERMES_AUTH = (
    Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    / "hermes"
    / "auth.json"
)
LOCAL_SECRETS = Path.home() / ".secrets"
CT_HOST = os.environ.get("FINBOT_CT_HOST", "root@192.168.1.200")
CT_SECRETS = "/opt/finbot/secrets"


def _jwt_left(token: str) -> float | None:
    if not token or token.count(".") != 2:
        return None
    try:
        body = json.loads(base64.urlsafe_b64decode(token.split(".")[1] + "=="))
        exp = body.get("exp")
        return None if exp is None else float(exp) - time.time()
    except Exception:
        return None


def _load_grok_refresh() -> tuple[str, str]:
    if not GROK_AUTH.is_file():
        raise SystemExit(f"missing {GROK_AUTH} — log into Grok Build first")
    data = json.loads(GROK_AUTH.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise SystemExit("empty grok auth.json")
    # Prefer non-expired entry with refresh_token
    best = None
    for key, val in data.items():
        if not isinstance(val, dict):
            continue
        rt = str(val.get("refresh_token") or "").strip()
        if not rt:
            continue
        cid = str(val.get("oidc_client_id") or CLIENT_ID_DEFAULT).strip()
        best = (rt, cid or CLIENT_ID_DEFAULT)
        break
    if not best:
        raise SystemExit("no refresh_token in ~/.grok/auth.json")
    return best


def refresh(rt: str, client_id: str) -> dict:
    resp = httpx.post(
        TOKEN_ENDPOINT,
        data={
            "grant_type": "refresh_token",
            "client_id": client_id,
            "refresh_token": rt,
        },
        headers={"Accept": "application/json"},
        timeout=25.0,
    )
    if resp.status_code != 200:
        raise SystemExit(
            f"oauth refresh HTTP {resp.status_code}: {(resp.text or '')[:200]}"
        )
    payload = resp.json()
    access = str(payload.get("access_token") or "").strip()
    if not access:
        raise SystemExit("refresh missing access_token")
    new_rt = str(payload.get("refresh_token") or rt).strip()
    left = _jwt_left(access)
    if left is not None and left < 60:
        raise SystemExit(f"refresh returned near-dead JWT left={left:.0f}s")
    return {
        "access_token": access,
        "refresh_token": new_rt,
        "client_id": client_id,
        "base_url": "https://api.x.ai/v1",
        "token_endpoint": TOKEN_ENDPOINT,
        "source": "grok_build_auth.json",
        "installed_at": time.time(),
        "expires_in": payload.get("expires_in"),
        "expires_at": time.time() + float(payload.get("expires_in") or 21600),
        "last_refresh": time.time(),
        "token_type": str(payload.get("token_type") or "Bearer"),
    }


def _write_bundle(path: Path, bundle: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    access = path.parent / "xai_api_key.txt"
    access.write_text(bundle["access_token"] + "\n", encoding="utf-8")
    try:
        os.chmod(access, 0o600)
    except OSError:
        pass


def _patch_hermes_pool(bundle: dict) -> None:
    if not HERMES_AUTH.is_file():
        print("hermes auth.json missing; skip hermes pool patch")
        return
    store = json.loads(HERMES_AUTH.read_text(encoding="utf-8"))
    pool = store.setdefault("credential_pool", {})
    entries = pool.get("xai-oauth")
    if not isinstance(entries, list) or not entries:
        entries = [
            {
                "id": "supergrok-sync",
                "label": "SuperGrok (synced from Grok Build)",
                "auth_type": "oauth",
                "priority": 0,
                "source": "sync_supergrok_oauth_from_grok",
                "base_url": "https://api.x.ai/v1",
            }
        ]
        pool["xai-oauth"] = entries
    e0 = entries[0] if isinstance(entries[0], dict) else {}
    e0["access_token"] = bundle["access_token"]
    e0["refresh_token"] = bundle["refresh_token"]
    e0["expires_at"] = bundle.get("expires_at")
    e0["last_refresh"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    e0["last_status"] = "ok"
    e0.pop("last_error_code", None)
    e0.pop("last_error_message", None)
    e0.pop("last_error_reason", None)
    entries[0] = e0
    # clear revoked cooldown-ish fields on provider blob if present
    prov = (store.get("providers") or {}).get("xai-oauth")
    if isinstance(prov, dict):
        tokens = prov.setdefault("tokens", {})
        if isinstance(tokens, dict):
            tokens["access_token"] = bundle["access_token"]
            tokens["refresh_token"] = bundle["refresh_token"]
        prov["last_refresh"] = e0["last_refresh"]
    HERMES_AUTH.write_text(json.dumps(store, indent=2) + "\n", encoding="utf-8")
    print(f"patched {HERMES_AUTH}")


def _push_ct(local_bundle: Path, local_key: Path) -> None:
    remote_bundle = f"{CT_SECRETS}/xai_oauth_bundle.json"
    remote_key = f"{CT_SECRETS}/xai_api_key.txt"
    for local, remote in ((local_bundle, remote_bundle), (local_key, remote_key)):
        subprocess.check_call(
            ["scp", "-o", "BatchMode=yes", str(local), f"{CT_HOST}:{remote}"]
        )
    # also mirror under /root/.secrets for non-FINBOT_SECRETS_DIR readers
    subprocess.check_call(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            CT_HOST,
            (
                "mkdir -p /root/.secrets; "
                f"cp -a {remote_bundle} /root/.secrets/xai_oauth_bundle.json; "
                f"cp -a {remote_key} /root/.secrets/xai_api_key.txt; "
                f"chmod 600 {remote_bundle} {remote_key} "
                "/root/.secrets/xai_oauth_bundle.json /root/.secrets/xai_api_key.txt; "
                # clear revoke cooldown markers if any leftover shape
                "python3 - <<'PY'\n"
                "import json\n"
                f"p='{remote_bundle}'\n"
                "d=json.loads(open(p,encoding='utf-8').read())\n"
                "d.pop('last_refresh_error',None)\n"
                "d.pop('last_refresh_error_at',None)\n"
                "open(p,'w',encoding='utf-8').write(json.dumps(d,indent=2)+'\\n')\n"
                "print('ct_bundle_ok')\n"
                "PY\n"
                "systemctl restart finbot-agent; sleep 3; systemctl is-active finbot-agent"
            ),
        ]
    )
    print(f"pushed to {CT_HOST}:{CT_SECRETS} and restarted finbot-agent")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--push-ct",
        action="store_true",
        help="scp bundle to FinBot CT and restart finbot-agent",
    )
    ap.add_argument("--skip-hermes", action="store_true")
    args = ap.parse_args()

    rt, cid = _load_grok_refresh()
    print(f"refreshing from {GROK_AUTH} client_id={cid}")
    bundle = refresh(rt, cid)
    left = _jwt_left(bundle["access_token"])
    print(f"refresh_ok access_left_s={left:.0f}" if left is not None else "refresh_ok")

    # Also update ~/.grok/auth.json refresh if rotated (keep Grok Build alive)
    try:
        gdata = json.loads(GROK_AUTH.read_text(encoding="utf-8"))
        for key, val in list(gdata.items()):
            if isinstance(val, dict) and val.get("refresh_token"):
                val["refresh_token"] = bundle["refresh_token"]
                val["expires_at"] = time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ",
                    time.gmtime(time.time() + float(bundle.get("expires_in") or 21600)),
                )
                # store access for consumers that look here
                val["access_token"] = bundle["access_token"]
                gdata[key] = val
                break
        GROK_AUTH.write_text(json.dumps(gdata, indent=2) + "\n", encoding="utf-8")
        print(f"updated {GROK_AUTH}")
    except Exception as e:
        print(f"warn: could not update grok auth: {e}")

    LOCAL_SECRETS.mkdir(parents=True, exist_ok=True)
    local_bundle = LOCAL_SECRETS / "xai_oauth_bundle.json"
    local_key = LOCAL_SECRETS / "xai_api_key.txt"
    # strip error markers
    bundle.pop("last_refresh_error", None)
    bundle.pop("last_refresh_error_at", None)
    _write_bundle(local_bundle, bundle)
    print(f"wrote {local_bundle}")
    print(f"wrote {local_key}")

    if not args.skip_hermes:
        _patch_hermes_pool(bundle)

    if args.push_ct:
        _push_ct(local_bundle, local_key)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
