#!/usr/bin/env python3
"""SuperGrok OAuth keep-alive for FinBot (CT watchdog / manual).

Refreshes xai_oauth_bundle.json when the access JWT is inside the skew window
(~1h of ~6h life). Exit codes:
  0  ok (token alive; refreshed if needed)
  3  dead (missing bundle / invalid_grant / cannot mint access)
  4  unexpected error

Never prints tokens. Safe to run every few minutes from finbot-watchdog.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path


def main() -> int:
    os.chdir("/opt/market-maker-sim")
    sys.path.insert(0, "/opt/market-maker-sim")
    os.environ.setdefault("FINBOT_SECRETS_DIR", "/opt/finbot/secrets")
    os.environ.setdefault("PYTHONPATH", "/opt/market-maker-sim")

    try:
        from src.agent.supergrok_refresh import (
            DEFAULT_SKEW_SECONDS,
            access_token_alive,
            ensure_fresh_access_token,
            jwt_exp,
            load_bundle,
        )
    except Exception as e:
        print(f"SUPERGROK=import_fail err={type(e).__name__}:{e}")
        return 4

    bundle = load_bundle()
    if not bundle:
        print("SUPERGROK=dead reason=no_bundle")
        return 3

    has_refresh = bool(str(bundle.get("refresh_token") or "").strip())
    last_err = str(bundle.get("last_refresh_error") or "")
    last_err_at = float(bundle.get("last_refresh_error_at") or 0.0)

    # Prefer proactive refresh inside skew; force once if access dead.
    token = ensure_fresh_access_token(force=False, skew_seconds=DEFAULT_SKEW_SECONDS)
    refreshed = False
    if not token:
        token = ensure_fresh_access_token(force=True, skew_seconds=DEFAULT_SKEW_SECONDS)
        refreshed = True

    if not token or not access_token_alive(token, skew_seconds=0):
        reason = "refresh_failed"
        if "invalid_grant" in last_err:
            reason = "invalid_grant"
        elif not has_refresh:
            reason = "no_refresh_token"
        age = int(time.time() - last_err_at) if last_err_at else -1
        print(
            f"SUPERGROK=dead reason={reason} has_refresh={int(has_refresh)} "
            f"last_err_age_s={age} "
            f"hint=re-run desktop scripts/sync_supergrok_oauth_from_grok.py --push-ct"
        )
        return 3

    exp = jwt_exp(token)
    left = (float(exp) - time.time()) if exp else None
    left_s = f"{left:.0f}" if left is not None else "?"
    # Re-read bundle for refresh bookkeeping
    b2 = load_bundle() or {}
    last_refresh = b2.get("last_refresh")
    print(
        f"SUPERGROK=ok left_s={left_s} has_refresh={int(has_refresh)} "
        f"forced={int(refreshed)} last_refresh={last_refresh}"
    )
    # Soft warn when life is short even after refresh path
    if left is not None and left < 900:
        print("SUPERGROK=warn short_ttl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
