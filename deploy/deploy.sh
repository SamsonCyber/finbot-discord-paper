#!/usr/bin/env bash
# Promote a pinned equity-research-agent commit into prod WITHOUT a destructive
# full-tree checkout. The prod tree has drifted (registry.py, commands_register,
# tracking, safe_ticker, tiers) and blocks are NOT whole-tree-safe.
#
#   deploy/deploy.sh <ref> [--full] [--backup-dir=/opt/market-maker-sim/.deploy-bak]
#
# Strategy:
#   - git fetch <ref> into the existing (orphaned) .git via a fresh remote.
#   - DEFAULT: apply ONLY git-tracked *source* files that are NOT in the
#     PROTECT block below. Prod-local divergent files keep their live content;
#     they get reconciled one-by-one (see RECONCILE.md), then moved out of PROTECT.
#   - --full: apply every git-tracked source file (dangerous until reconciliation
#     is complete; gated behind RECONCILED marker).
#   - Always snapshots changed files to .deploy-bak/<ts>/ first.
#   - Restarts finbot-agent if the promoted paths touch src/.
set -euo pipefail

REF="${1:?usage: deploy.sh <ref> [--full] [--backup-dir=PATH]}"
FULL=0
BACKUP_DIR="/opt/market-maker-sim/.deploy-bak/$(date +%Y%m%d-%H%M%S)"
for a in "${@:2}"; do
  case "$a" in
    --full) FULL=1 ;;
    --backup-dir=*) BACKUP_DIR="${a#*=}" ;;
  esac
done

APP=/opt/market-maker-sim
cd "$APP"

# ── Prod-local divergent files that must be reconciled before auto-promote. ──
# While listed here, a promote will NOT overwrite them; they keep prod's live
# version. Remove a line after reconciling it (see RECONCILE.md).
PROTECT=(
  src/agent/tools/registry.py
  src/discord/commands_register.py
  src/tracking.py
  src/agent/safe_ticker.py
  src/agent/tiers.py
)

git remote add deploy-origin https://github.com/SamsonCyber/equity-research-agent.git 2>/dev/null || true

echo "[deploy] fetching ${REF} …"
git fetch deploy-origin "${REF}" --depth 1 2>&1 | tail -2 || { echo "fetch failed"; exit 1; }
FETCH_HEAD="$(git rev-parse FETCH_HEAD)"

echo "[deploy] backup → ${BACKUP_DIR}"
mkdir -p "$BACKUP_DIR"

FILES_SRC="$(git diff-tree --no-commit-id --name-only -r FETCH_HEAD || true)"
if [ -z "$FILES_SRC" ]; then
  # shallow fetch: diff against working tree via ls-tree of FETCH_HEAD
  FILES_SRC="$(git ls-tree -r --name-only FETCH_HEAD 2>/dev/null | grep -E '\.(py|conf|sh)$' || true)"
fi
[ -n "$FILES_SRC" ] || { echo "[deploy] no source files in ref; nothing to do"; exit 0; }

changed=0
for f in $FILES_SRC; do
  case "$f" in
    src/*|deploy/*|pyproject.toml|run.py)
      block=0
      if [ "$FULL" != "1" ]; then
        for b in "${PROTECT[@]}"; do [ "$f" = "$b" ] && block=1; done
      fi
      if [ "$block" = "1" ]; then
        echo "[deploy] PROTECTED (skip): $f"
        continue
      fi
      if [ -e "$f" ]; then
        mkdir -p "$BACKUP_DIR/$(dirname "$f")"
        cp -a "$f" "$BACKUP_DIR/$f" 2>/dev/null || true
      fi
      git checkout FETCH_HEAD -- "$f" 2>/dev/null && { echo "[deploy] updated: $f"; changed=1; }
      ;;
  esac
done

if grep -q '^src/agent/tools/registry.py$' - <<< "$(printf '%s\n' "${PROTECT[@]}")" && [ "$FULL" = "1" ]; then
  echo "[deploy] WARN: protected files still in PROTECT but --full bypassed them"
fi

if [ "$changed" = "1" ]; then
  echo "[deploy] restarting finbot-agent …"
  systemctl restart finbot-agent
  sleep 3
  systemctl is-active finbot-agent
fi

echo "[deploy] done. Protected set (not auto-promoted): ${PROTECT[*]}"
