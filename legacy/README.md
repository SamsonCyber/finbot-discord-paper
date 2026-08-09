# Legacy / quarantined code

This directory holds large off-path stacks that are **not** part of the default
equity-research-agent product surface (Discord research agent + tools).

| Path | Former location | Notes |
|------|-----------------|--------|
| `backtesting/` | `src/backtesting/` | Autoresearch / torch / walk-forward |
| `agents/` | `src/agents/` | Multi-agent arena (not `src/agent`) |
| `simulation/` | `src/simulation/` | Market sim / order book |
| `root_modules/` | various `src/*.py` | MM engine, dashboards, wf kernels, etc. |

## Why

The public package is a natural-language equity research agent. Shipping ~100k
lines of market-maker sim and research loops as required core made the tree
unmaintainable and the install dishonest.

## How to use legacy

Add `legacy/` to `PYTHONPATH` or copy modules back under `src/` only if you
intentionally run the old research/MM paths. Default `pip install` / agent
entry (`src.discord`, `src.agent`) does not import these packages.

`src/backtesting` and `src/agents` are **stub packages** that raise
`ImportError` with a pointer here, so accidental imports fail loudly.
