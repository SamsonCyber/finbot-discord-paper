"""Import-boundary gate for the scan-preset layering.

Enforces the lamination contract:
  - pure core (scan_preset_logic) may only import stdlib (dataclasses, enum).
    Zero discord / network / logging-of-side-effects.
  - I/O + orchestrator (scan_preset_interaction) must not import scanner
    internals or agent state for business decisions (kept to the pure core +
    delivery/config adapters only).

This is a deterministic AST check (no network, no runtime imports) so it can
run on any host and fail CI loudly if a boundary is crossed.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PURE = REPO / "src/agent/scan_preset_logic.py"
IO = REPO / "src/agent/scan_preset_interaction.py"

# Pure core may only import from stdlib (whitelist by top-level module).
_ALLOWED_PURE_TOP = {"dataclasses", "enum", "__future__"}


def _top_level(module: str) -> str:
    return (module or "").split(".")[0]


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.append(node.module)
    return out


def test_pure_core_bounded_imports():
    bad = [_top_level(m) for m in _imports(PURE) if _top_level(m) not in _ALLOWED_PURE_TOP]
    assert not bad, f"scan_preset_logic must only import stdlib; got: {sorted(set(bad))}"


def test_io_layer_bounded_imports():
    # I/O + orchestrator may use discord, the pure core, and known adapters.
    allowed = {
        "asyncio", "logging", "threading", "typing", "__future__",  # stdlib
        "discord",  # interaction/adapter layer
        "src.agent.scan_preset_logic",  # the pure core
        "src.discord.config",  # footer/colors
        "src.gateway.delivery",  # send helpers
    }
    bad = [m for m in _imports(IO) if m not in allowed]
    assert not bad, f"scan_preset_interaction escapes allowed imports: {sorted(set(bad))}"
