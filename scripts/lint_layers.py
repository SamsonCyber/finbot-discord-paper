#!/usr/bin/env python3
"""Enforce the 4-layer import architecture on src/.

Layer contract (lamination bottom-up):

  L0  src/models/     PURE layer. Immutable data + deterministic math only.
                      Forbidden: I/O libraries (yfinance/httpx/requests/urllib/
                      sqlite3/socket) and ALL sibling domain packages.
  L1  src/analysis/   ORCHESTRATOR/data layer. May import src.models + stdlib +
                      I/O adapters. Forbidden: upward imports into agent/discord.
  L2  src/agent/      AGENT/top orchestrator. Imports analysis + models freely.
      src/discord/, src/feeds/, src/gateway/, src/portfolio/, src/macro/,
      src/alerts/, src/earnings/, src/reports/, src/journal/
                      I/O adapters + thin orchestrators. May consume analysis.

Enforced globally:
  - No `import *` outside of __init__.py (hides dependency edges).
  - No dormant/lazy imports re-introduced inside functions that skip the check.

Rules are by package boundary, not by file, so adding a file is safe. Run:
    python scripts/lint_layers.py            # report only
    python scripts/lint_layers.py --strict   # exit 1 on any violation
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

# I/O libraries a "pure" model must never import directly.
IO_LIBS = {
    "yfinance", "httpx", "requests", "urllib", "urllib3", "sqlite3",
    "socket", "feedparser", "selenium", "playwright", "fastapi", "uvicorn",
    "discord", "apscheduler", "bs4", "beautifulsoup4", "lxml",
}

# Sibling domain packages under src/ (forbidden below the layer that owns them).
DOMAIN_PKGS = {
    "analysis", "agent", "discord", "feeds", "gateway", "portfolio", "macro",
    "alerts", "earnings", "reports", "journal", "scanner", "social",
    "social_intel", "social_volume", "congress", "tracking",
    "production_signals", "paper_trading", "crash_monitor", "feedback",
    "input_guard", "rumor_detector", "bugfix_agent", "wf_kernel",
    "wf_kernel_native", "auth", "auth_middleware", "models",
}

# L0 may import these (pure compute + stdlib + numpy/scipy).
MODEL_ALLOWED_THIRD_PARTY = {"numpy", "scipy"}


def _module_for(path: Path) -> str:
    rel = path.relative_to(SRC)
    parts = list(rel.parts)
    parts[-1] = parts[-1].removesuffix(".py")
    return "src." + ".".join(parts)


def _layer_for(module: str) -> int:
    seg = module.split(".")
    if len(seg) < 2:
        return 0
    pkg = seg[1]
    if pkg == "models":
        return 0
    if pkg == "analysis":
        return 1
    if pkg in {"agent", "discord", "feeds", "gateway", "portfolio", "macro",
               "alerts", "earnings", "reports", "journal"}:
        return 2
    # Unclassified top-level src modules (scanner, auth, tracking, feeds, ...)
    # are adapters/orchestrators, NOT the pure model layer. Treat as L2 so we
    # only flag packages we are actually governing (models/analysis/agent).
    return 2


def _first_pkg(impname: str) -> str | None:
    """Return the top-level package of an import, or None if not src-ish."""
    parts = impname.split(".")
    if not parts or parts[0] != "src":
        return None
    return parts[1] if len(parts) > 1 else None


def scan(py: Path) -> list[str]:
    issues: list[str] = []
    src_text = py.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(src_text)
    except SyntaxError as e:
        return [f"{py.relative_to(SRC)}: SYNTAX {e}"]
    mod = _module_for(py)
    layer = _layer_for(mod)

    is_init = py.name == "__init__.py"
    # Intentional re-export barrels may opt out with a # lint-layers: barrel marker.
    is_barrel = "lint-layers: barrel" in src_text or "lint-layers: exempt" in src_text

    for node in ast.walk(tree):
        # import *  (hides edges; only legal in __init__ or marked barrels)
        if isinstance(node, ast.ImportFrom) and node.names:
            for alias in node.names:
                if alias.name == "*":
                    if not (is_init or is_barrel):
                        issues.append(
                            f"{py.relative_to(SRC)}:{node.lineno}: star import "
                            f"'from {node.module} import *' hides dependency edges"
                        )

        # absolute import: `import X` or `from X import ...`
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check(alias.name, node.lineno, layer, mod, py, issues)
        elif isinstance(node, ast.ImportFrom) and node.module:
            _check(node.module, node.lineno, layer, mod, py, issues, is_init)

    return issues


def _check(impname: str, lineno: int, layer: int, mod: str, py: Path,
           issues: list[str], is_init: bool = False) -> None:
    pkg = _first_pkg(impname)
    if pkg is None:
        top = impname.split(".")[0]
        if layer == 0 and top in IO_LIBS and top not in MODEL_ALLOWED_THIRD_PARTY:
            issues.append(
                f"{py.relative_to(SRC)}:{lineno}: L0 pure layer imports "
                f"side-effect lib '{top}'"
            )
        return

    # src.* internal edge
    if pkg == "models":
        return  # everyone may use models
    if pkg == "analysis":
        if layer == 0:
            issues.append(
                f"{py.relative_to(SRC)}:{lineno}: L0 models importing L1 "
                f"'src.{pkg}' (upward dependency)"
            )
        return
    if pkg in {"agent", "discord", "feeds", "gateway", "portfolio", "macro",
               "alerts", "earnings", "reports", "journal"}:
        if layer <= 1:
            issues.append(
                f"{py.relative_to(SRC)}:{lineno}: L{layer} importing "
                f"L2 'src.{pkg}' (upward dependency)"
            )
        return
    # any other top-level src module
    if layer == 0 and pkg in DOMAIN_PKGS:
        issues.append(
            f"{py.relative_to(SRC)}:{lineno}: L0 pure layer imports 'src.{pkg}'"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if any violation found (CI gate)")
    ap.add_argument("--paths", nargs="*", default=None,
                    help="limit scan to these src subpaths")
    args = ap.parse_args()

    base = SRC
    targets: list[Path] = []
    if args.paths:
        for p in args.paths:
            pp = SRC / p
            if pp.is_dir():
                targets.extend(pp.rglob("*.py"))
            elif pp.is_file():
                targets.append(pp)
    else:
        targets = list(base.rglob("*.py"))

    targets = [p for p in targets if "__pycache__" not in str(p)]

    all_issues: list[str] = []
    for p in sorted(targets):
        all_issues.extend(scan(p))

    if all_issues:
        print(f"IMPORT-BOUNDARY VIOLATIONS ({len(all_issues)}):")
        for i in sorted(set(all_issues)):
            print("  " + i)
    else:
        print("IMPORT-BOUNDARY OK")

    return 1 if (args.strict and all_issues) else 0


if __name__ == "__main__":
    raise SystemExit(main())
