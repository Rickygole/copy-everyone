#!/usr/bin/env bash
# Fire one or more LIVE applications. The apply flow now auto-fetches any emailed
# security code from the personal Gmail (via IMAP) itself, so no external poller
# is needed. Enables live submit for the batch, then resets the flag on exit.
#
#   Usage:  bash scripts/complete_apply.sh <job_id> [job_id ...]
#   e.g.:   bash scripts/complete_apply.sh 4000 4131 1187
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
export OLLAMA_HOST=http://127.0.0.1:11434
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

[ "$#" -ge 1 ] || { echo "usage: complete_apply.sh <job_id> [job_id ...]"; exit 1; }

reset_flag() { sed -i '' 's/^CAREEROPS_ALLOW_LIVE_SUBMIT=true/CAREEROPS_ALLOW_LIVE_SUBMIT=false/' .env 2>/dev/null || true; }

# Force-reset the flag to false FIRST, before ever enabling it, regardless of
# how a PRIOR run of this script died. The `trap reset_flag EXIT` below does
# NOT run on kill -9 / an OOM kill (EXIT traps only fire on a normal shell
# exit or a caught/uncaught signal the shell actually handles -- SIGKILL
# cannot be caught by anything, ever), so a prior run killed mid-flight could
# leave CAREEROPS_ALLOW_LIVE_SUBMIT=true armed in .env indefinitely, silently
# re-enabling live submits for whatever runs `careerops` next (cron, a manual
# invocation, etc). Read-and-reset here closes that gap: no matter why the
# flag is currently "true" when this script starts, it is unconditionally
# reset to "false" before this run enables it for its own (bounded) duration.
reset_flag
trap reset_flag EXIT
sed -i '' 's/^CAREEROPS_ALLOW_LIVE_SUBMIT=false/CAREEROPS_ALLOW_LIVE_SUBMIT=true/' .env

for J in "$@"; do
  echo ""
  echo "==================== applying to job $J (LIVE) ===================="
  uv run careerops apply-one "$J" --live --code-timeout 420
done

echo ""
echo "==================== verifying confirmations ===================="
uv run careerops verify --since-days 1 || true
