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
        "src.agent.task_refs",  # I/O-adjacent background-task spawner
        "src.discord.config",  # footer/colors
        "src.gateway.delivery",  # send helpers
    }
    bad = [m for m in _imports(IO) if m not in allowed]
    assert not bad, f"scan_preset_interaction escapes allowed imports: {sorted(set(bad))}"


def test_task_refs_spawn_bg_rejects_non_coroutine():
    from src.agent.task_refs import spawn_bg

    try:
        spawn_bg(42)  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("spawn_bg must reject non-coroutines (R5 contract)")


def test_task_refs_spawn_bg_runs_and_completes():
    import asyncio

    from src.agent.task_refs import spawn_bg

    done: list[int] = []

    async def work(v: int) -> None:
        await asyncio.sleep(0)
        done.append(v)

    async def runner() -> None:
        t1 = spawn_bg(work(1))
        t2 = spawn_bg(work(2))
        await asyncio.gather(t1, t2)

    asyncio.run(runner())
    assert sorted(done) == [1, 2]
