# Reconciliation Plan — prod `.200` vs `equity-research-agent` repo

Goal: prod becomes a PROMOTED, tracked checkout of `SamsonCyber/equity-research-agent`
(via `deploy/deploy.sh` + a pinned commit), instead of a hand-synced drift pile.

## The gap

- **Prod `.200`** is currently an orphaned single-commit git repo
  (`46c5068 Initial commit — MiroFish Market Maker Detector`), no remote, no
  promoted history. Its live source files have drifted ahead/behind the repo.
- **Origin `main`** = `aaf7581` (clean public baseline; legacy/backtesting quarantined).
- **Origin `finbot/dm-ux-sec-x`** = `61322ba` (branch where prod-fixing work lands:
  bugfixes + import-boundary linter). This is the promote source.

`deploy/deploy.sh` fetches the pinned ref and applies ONLY git-tracked source
files that are not in its PROTECT set identifying each until reconciled.

## Protected files (prod-local, must reconcile one-by-one)

| File (prod) | Prod state | Repo state | Action |
|---|---|---|---|
| `src/agent/tools/registry.py` | 819 ln, adds `discover_scan_fields`/`run_crypto_scan` (handlers MISSING → outage bug, now hasattr-guarded). | 795 ln, no crypto/discover tools. | Port prod's guarded version OR drop dead tools; adopt repo's mixin split. Folder under registrar. |
| `src/discord/commands_register.py` | 3.7k ln god file, explicit-import refactor (differs from repo's). | Same god file, explicit-import refactor (mine). | Merge deltas; both already de-star-imported. |
| `src/tracking.py` | Legacy `Dict/Optional` typing + logger fix applied. | Legacy, `dict[...]` typing + logger fix. | Adopt repo typing; keep prod's other deltas. |
| `src/agent/safe_ticker.py` | Has `.bak` variants, prod-evolved. | Repo version. | Merge carefully (price path). |
| `src/agent/tiers.py` | Prod-evolved (`.bak` present). | Repo version. | Merge; tier semantics are security-sensitive. |

Reconcile order (each gets its OWN commit on `finbot/dm-ux-sec-x`, then removed
from PROTECT in `deploy/deploy.sh`):

1. `src/tracking.py` — pure typing convergence, low risk.
2. `src/discord/commands_register.py` — both already explicit-import; diff & merge.
3. `src/agent/tools/registry.py` — fold the hasattr-guard fix into the repo's
   registry AND decide: keep `discover_scan_fields`/`run_crypto_scan` (need real
   handlers) or drop them. This file caused the 2026-08-11 outage.
4. `src/agent/tiers.py` — security-sensitive; pair with a tier regression test.
5. `src/agent/safe_ticker.py` — price-path sensitive; pair with price-grounding test.

## Promote flow (once reconciled)

```bash
# on desktop: cut a release
git push origin finbot/dm-ux-sec-x
# on prod:
sudo deploy/deploy.sh finbot/dm-ux-sec-x            # safe: skips PROTECT block
sudo deploy/deploy.sh finbot/dm-ux-sec-x --full     # only after all reconciled
```

## Non-goals / out of scope for this pass

- No Redis. Drift is a VCS problem, not a state-store problem; a second store on
  a 1GB box adds a babysitting surface with zero benefit for file-version sync.
- Scanners/loops remain OFF in prod (AGENTIC-only is intentional); deploy.sh only
  restarts finbot-agent, it does not enable disabled surfaces.
- Secrets stay out of git (data/, .env, *.log ignored). deploy.sh does not touch
  `data/`, `deploy/finbot-agent.service.d/`, or any secret file.
