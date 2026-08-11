#!/usr/bin/env python3
"""Run full Finbot tool matrix audit → JSON report."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.tool_audit import (
    SLOW_AUDIT_TOOLS,
    inventory,
    run_matrix,
    spotcheck_high_churn,
    write_report,
)


def _load_finbot_agent_env() -> dict[str, str]:
    """Import Environment= from finbot-agent unit so audit matches production path."""
    loaded: dict[str, str] = {}
    if os.environ.get("FINBOT_AUDIT_SKIP_SYSTEMD_ENV", "").strip() in ("1", "true", "yes"):
        return loaded
    try:
        blob = subprocess.check_output(
            ["systemctl", "show", "finbot-agent", "-p", "Environment", "--value"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return loaded
    for part in blob.split():
        if "=" not in part:
            continue
        k, _, v = part.partition("=")
        if k and k not in os.environ:
            os.environ[k] = v
            loaded[k] = v
        elif k:
            # Prefer service env for chart/TV/secrets keys when already present empty
            if k.startswith(("RAVEN_CHART", "FINBOT_CHART", "FINBOT_SECRETS", "FINBOT_TV")):
                os.environ[k] = v
                loaded[k] = v
    return loaded


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Finbot tool audit matrix")
    p.add_argument("--out", type=Path, required=True, help="matrix JSON path")
    p.add_argument("--spot", type=Path, default=None, help="spotcheck JSON path")
    p.add_argument("--skip-slow", action="store_true")
    p.add_argument(
        "--slow-only",
        action="store_true",
        help="Run only SLOW_AUDIT_TOOLS (always invoked; not skip-slowed).",
    )
    p.add_argument("--inventory-only", action="store_true")
    p.add_argument(
        "--no-systemd-env",
        action="store_true",
        help="Do not load finbot-agent Environment= into process",
    )
    args = p.parse_args(argv)

    if args.no_systemd_env:
        os.environ["FINBOT_AUDIT_SKIP_SYSTEMD_ENV"] = "1"
    env_loaded = _load_finbot_agent_env()

    if args.inventory_only:
        inv = inventory()
        write_report(args.out, inv)
        print(json.dumps({"registry": inv["registry_count"], "orphans": len(inv["orphans"])}))
        return 0

    if args.slow_only:
        matrix = run_matrix(
            tools=list(SLOW_AUDIT_TOOLS),
            skip_slow=False,
            is_owner=True,
        )
    else:
        matrix = run_matrix(skip_slow=args.skip_slow, is_owner=True)
    matrix["audit_env_loaded"] = sorted(env_loaded.keys())
    write_report(args.out, matrix)
    print(
        json.dumps(
            {
                "registry": matrix["inventory"]["registry_count"],
                "counts": matrix["counts"],
                "orphans": len(matrix["inventory"]["orphans"]),
                "env_loaded_n": len(env_loaded),
            }
        )
    )
    if args.spot:
        spot = spotcheck_high_churn()
        write_report(args.spot, spot)
        print(json.dumps({"spot": [c["tool"] + ":" + c["status"] for c in spot["checks"]]}))
    # Gate: hard_fail must be zero for a green suite (inspect JSON counts for soft_fail policy).
    hard = int((matrix.get("counts") or {}).get("hard_fail") or 0)
    return 1 if hard > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
