# Chart QA procedure (live / operator)

Follow these steps on a machine with this repo and network.  
Do not invent tools; use the shipped registry and `fetch_chart_sync` only.

## Product path (TV)

Agent chart is **TradingView first** (`prefer_tv=True`). Matplotlib is
emergency backup only. The **TV-only measurement cycle** uses
`allow_fallback=False` so mpl cannot be credited as a product win.

## Preconditions

1. `cd` to `equity-research-agent` root.
2. `PYTHONPATH=.` (or install package editable).
3. TV path: `RAVEN_CHART_REMOTE=1` and `RAVEN_CHART_SERVICE_URL` (example
   `http://127.0.0.1:8766` when a local TV capture service is up).

## Automated gates (must pass before claim)

```bash
# TV-only unit + Gherkin (product measurement)
python -m pytest tests/test_chart_tv_only.py -q

# Chart suite slice
python -m pytest tests/test_chart_reliability.py tests/test_chart_simple_path.py \
  tests/test_chart_snapshot_contract.py tests/test_chart_stress.py \
  tests/test_chart_pure_helpers.py tests/test_chart_tv_only.py -q

# TV-only perf (live host or honest skip — never mpl rebranded as TV)
RAVEN_CHART_REMOTE=1 RAVEN_CHART_SERVICE_URL=http://127.0.0.1:8766 \
  python scripts/chart_tv_bench.py --out chart_tv_perf.json
```

## Manual / live TV scenarios (real tickers)

Use liquid symbols (SPY, QQQ, AAPL). Confirm `image_ready` and `source` honesty
(TV vs matplotlib backup). Never claim TV when source is mpl.
