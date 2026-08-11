#!/usr/bin/env python3
"""Interactive SuperGrok device-code re-auth (offline_access).

Prints a URL + user code, polls until tokens arrive, writes:
  ~/.secrets/xai_oauth_bundle.json
  ~/.secrets/xai_api_key.txt
and optionally pushes to FinBot CT + restarts finbot-agent.

Usage:
  py -3 scripts/reauth_supergrok_device.py
  py -3 scripts/reauth_supergrok_device.py --push-ct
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

CLIENT_ID = "b1a00492-073a-47ea-816f-4c329264a828"
SCOPE = "openid profile email offline_access grok-cli:access api:access"
DEVICE_URL = "https://auth.x.ai/oauth2/device/code"
TOKEN_URL = "https://auth.x.ai/oauth2/token"
LOCAL_SECRETS = Path.home() / ".secrets"
CT_HOST = os.environ.get("FINBOT_CT_HOST", "root@192.168.1.200")
CT_SECRETS = "/opt/finbot/secrets"


def _jwt_left(token: str) -> float | None:
    if not token or token.count(".") != 2:
        return None
    try:
        body = json.loads(base64.urlsafe_b64decode(token.split(".")[1] + "=="))
        return float(body["exp"]) - time.time() if body.get("exp") else None
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push-ct", action="store_true")
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    with httpx.Client(timeout=30.0) as client:
        r = client.post(
            DEVICE_URL,
            data={"client_id": CLIENT_ID, "scope": SCOPE},
            headers={
                "Accept": "application/json",
                "Content-Type": "application/x-www-form-urlencoded",
            },
        )
        if r.status_code != 200:
            print(f"device_code HTTP {r.status_code}: {r.text[:300]}")
            return 1
        dc = r.json()
        device_code = dc["device_code"]
        user_code = dc["user_code"]
        verify = dc.get("verification_uri_complete") or dc.get("verification_uri")
        interval = int(dc.get("interval") or 5)
        expires_in = int(dc.get("expires_in") or 600)

    print("")
    print("=== SuperGrok re-auth required ===")
    print(f"1. Open: {verify}")
    print(f"2. Code:  {user_code}")
    print(f"   (expires in ~{expires_in}s)")
    print("Waiting for approval...")
    print("")

    deadline = time.time() + min(args.timeout, expires_in - 5)
    access = refresh = None
    with httpx.Client(timeout=30.0) as client:
        while time.time() < deadline:
            time.sleep(max(3, min(interval, 5)))
            tr = client.post(
                TOKEN_URL,
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "client_id": CLIENT_ID,
                    "device_code": device_code,
                },
                headers={
                    "Accept": "application/json",
                    "Content-Type": "application/x-www-form-urlencoded",
                },
            )
            if tr.status_code == 200:
                payload = tr.json()
                access = str(payload.get("access_token") or "").strip()
                refresh = str(payload.get("refresh_token") or "").strip()
                expires = payload.get("expires_in")
                break
            try:
                err = tr.json()
            except Exception:
                err = {"error": tr.text[:120]}
            code = err.get("error") or ""
            if code in ("authorization_pending", "slow_down"):
                if code == "slow_down":
                    interval = min(interval + 2, 15)
                print(".", end="", flush=True)
                continue
            if code == "access_denied":
                print("\nDenied by user.")
                return 2
            if code == "expired_token":
                print("\nDevice code expired; re-run.")
                return 3
            print(f"\nToken poll HTTP {tr.status_code}: {err}")
            return 4

    if not access or not refresh:
        print("\nTimed out waiting for approval.")
        return 5

    left = _jwt_left(access)
    print(f"\nApproved. access_left_s={left:.0f}" if left else "\nApproved.")

    bundle = {
        "access_token": access,
        "refresh_token": refresh,
        "client_id": CLIENT_ID,
        "base_url": "https://api.x.ai/v1",
        "token_endpoint": TOKEN_URL,
        "source": "device_code_reauth",
        "installed_at": time.time(),
        "last_refresh": time.time(),
        "expires_in": expires,
        "expires_at": time.time() + float(expires or 21600),
        "token_type": "Bearer",
    }
    LOCAL_SECRETS.mkdir(parents=True, exist_ok=True)
    bp = LOCAL_SECRETS / "xai_oauth_bundle.json"
    kp = LOCAL_SECRETS / "xai_api_key.txt"
    bp.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    kp.write_text(access + "\n", encoding="utf-8")
    print(f"wrote {bp}")
    print(f"wrote {kp}")

    # Patch Hermes pool for CLI parity
    hermes = (
        Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        / "hermes"
        / "auth.json"
    )
    if hermes.is_file():
        try:
            store = json.loads(hermes.read_text(encoding="utf-8"))
            pool = store.setdefault("credential_pool", {})
            entries = pool.get("xai-oauth")
            if not isinstance(entries, list) or not entries:
                entries = [{"id": "device-reauth", "label": "SuperGrok device", "auth_type": "oauth", "priority": 0, "base_url": "https://api.x.ai/v1"}]
                pool["xai-oauth"] = entries
            e0 = entries[0] if isinstance(entries[0], dict) else {}
            e0.update(
                {
                    "access_token": access,
                    "refresh_token": refresh,
                    "expires_at": bundle["expires_at"],
                    "last_refresh": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "last_status": "ok",
                    "source": "device_code_reauth",
                }
            )
            for k in ("last_error_code", "last_error_message", "last_error_reason"):
                e0.pop(k, None)
            entries[0] = e0
            hermes.write_text(json.dumps(store, indent=2) + "\n", encoding="utf-8")
            print(f"patched {hermes}")
        except Exception as e:
            print(f"warn hermes patch: {e}")

    if args.push_ct:
        for local, remote in ((bp, f"{CT_SECRETS}/xai_oauth_bundle.json"), (kp, f"{CT_SECRETS}/xai_api_key.txt")):
            subprocess.check_call(["scp", "-o", "BatchMode=yes", str(local), f"{CT_HOST}:{remote}"])
        subprocess.check_call(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                CT_HOST,
                (
                    "mkdir -p /root/.secrets; "
                    f"cp -a {CT_SECRETS}/xai_oauth_bundle.json /root/.secrets/; "
                    f"cp -a {CT_SECRETS}/xai_api_key.txt /root/.secrets/; "
                    f"chmod 600 {CT_SECRETS}/xai_oauth_bundle.json {CT_SECRETS}/xai_api_key.txt "
                    "/root/.secrets/xai_oauth_bundle.json /root/.secrets/xai_api_key.txt; "
                    "systemctl restart finbot-agent; sleep 3; systemctl is-active finbot-agent"
                ),
            ]
        )
        print(f"pushed to {CT_HOST} and restarted finbot-agent")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
