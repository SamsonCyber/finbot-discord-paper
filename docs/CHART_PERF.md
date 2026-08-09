# Chart performance baseline and ceiling

## TV product path (primary)

Measured with `scripts/chart_tv_bench.py` (`prefer_tv=True`, `allow_fallback=False`).
Only `source=tv` counts as success. Host down → JSON `skipped: true` (not mpl).

```bash
RAVEN_CHART_REMOTE=1 RAVEN_CHART_SERVICE_URL=http://127.0.0.1:8766 \
  PYTHONPATH=. python scripts/chart_tv_bench.py --out chart_tv_perf.json
```

Typical healthy hard TV capture class: tens of seconds (budget ~35–45s),
slot-bound under multi-user (`RAVEN_CHART_TV_SLOTS`).

## Matplotlib backup (secondary)

Measured with `scripts/chart_stress_bench.py` on real SPY OHLCV (yfinance) +
shipped `generate_chart` (matplotlib Agg). See also `{scratch}/chart_perf_*.json`
from the stress-test goal runs.

## Ceiling (what saturates)

| Layer | Bottleneck |
|-------|------------|
| Local matplotlib | CPU Agg render (~0.3–0.5s p50 sequential on 3mo daily SPY at dpi=150) |
| Concurrent mpl | Worker contention; wall ~2s for 6 jobs / 3 workers |
| TradingView remote | `RAVEN_CHART_TV_SLOTS` (default 1) + CDP host latency (~25s hard capture) |
| Disk | PNG write secondary (~100–200 KB) |

## Hypothesis: dpi=120 vs dpi=150

Knob: `generate_chart(..., dpi=…)` and env `RAVEN_CHART_MPL_DPI` on matplotlib fallback.

Result (same harness N): sequential p50 did **not** reliably improve at dpi=120
(noise / overhead dominated). Default remains **dpi=150**. Smaller files at 120
are real; speed win not proven → do not change product default.

## Operator re-run

```bash
PYTHONPATH=. python scripts/chart_stress_bench.py --out chart_perf_baseline.json
PYTHONPATH=. python scripts/chart_stress_bench.py --out chart_perf_after.json --hypothesis dpi120
```
