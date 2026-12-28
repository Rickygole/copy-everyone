#!/usr/bin/env bash
# Verify pending LIVE confirmations, then email the day's applied list to the
# digest address. Invoked by the 8AM launchd job (com.careerops.digest) and
# safe to run by hand. Never enables live submit; read-only + email only.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
export OLLAMA_HOST=127.0.0.1:11434
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p data/logs
STAMP="$(date +%Y%m%d-%H%M%S)"
{
  echo "==================== daily digest run $STAMP ===================="
  uv run careerops digest --send --verify
} >> "data/logs/digest-${STAMP}.log" 2>&1
