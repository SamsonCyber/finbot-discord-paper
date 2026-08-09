# Non-chart tool performance

Chart family is covered in `docs/CHART_PERF.md` when present. This doc is everything else
on the agent tool path (`ToolRegistry.call`).

## How to measure

```bash
# Full cold inventory (skips chart + heavy mutators by default)
PYTHONPATH=. python scripts/bench_all_tools.py --ticker SPY --cold --runs 1 \
  --out data/research/tool_bench_baseline.json

# Focus rebench after an opt
PYTHONPATH=. python scripts/_rebench_opt.py
```

Same entry as production: `ToolRegistry.call(..., is_owner=True)`.

## 2026-08-08 cold baseline → after (SPY, local desktop)

| Tool | Baseline ms | After ms | Notes |
|------|------------:|---------:|-------|
| catalyst_pack | 25023 | ~12700 | Parallel parts; wall ≈ X hop |
| x_search_ticker | 16907 | ~12500 | Default model `grok-4-1-fast` |
| get_congressional_trades | 4266 | ~1290 | Parallel live sources |
| dossier_deep | 1146 | ~660 | Parallel sections |
| dossier_quick | 1143 | ~1100–1600 | Tail SI+SEC parallel; yf noise |
| chase_guard | 854 | hist-warm + parallel ohlcv/tech | Network-bound |
| get_gex_profile | 678 | ~670 | Parallel ohlcv+options |

Warm path (L1/L2 tool cache): catalyst ~0.5s, x_search_ticker ~0.1ms.

## What we changed

1. **Parallel packs** — `catalyst_pack`, `dossier_deep`, `dossier_quick` tail,
   `chase_guard`, `get_gex_profile`, `compare_tickers` (per ticker).
2. **Congress** — live sources race in parallel; first non-empty wins with
   same preference order when multiple return data.
3. **X search model** — default SuperGrok model `grok-4-1-fast` (non-reasoning).
   Override: process env `FINBOT_X_SEARCH_MODEL` (historical prefix). A/B still returned 5 posts.
4. **CIK map** — process-global single-flight for `company_tickers.json`.

## Accuracy contract

- Same part/section keys as before.
- Soft-fail X in catalyst unchanged.
- Congress still suppresses synthetic as non-live (ok path returns empty
  trades + note, not fake disclosures).

## Remaining long poles

| Pole | Why | Next lever |
|------|-----|------------|
| SuperGrok `x_search` | ~10–15s Agent Tools hop | Install `X_BEARER_TOKEN` / `x_bearer_token.txt` (native API ~ms–1s) |
| Yahoo cold hist | ~0.5–1s | Already hist-cache + single-flight |
| Live congress | Sources often empty | Paid Quiver key if needed |
