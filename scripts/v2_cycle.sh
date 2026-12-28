#!/bin/bash
# One lazy-apply v2 cycle (run by launchd at 07:00, 12:00, 17:00).
# source -> pipeline-sync -> outcomes -> next-job (one job start to finish) x N.
# Each step is isolated: a failure is logged and the next step still runs.
# Submitting happens only when CAREEROPS_ALLOW_LIVE_SUBMIT=true in .env
# (false until the first 20 resumes are approved).
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO" || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
LOG="$REPO/data/logs/v2_cycle.log"
mkdir -p "$REPO/data/logs"
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }

if [ -e "$REPO/STOP" ]; then say "STOP file present; skipping cycle"; exit 0; fi

# Never overlap scripts/chrome_cycle.sh (or another v2 cycle). Lock dirs hold the
# owner's pid; a dead owner's lock is stale and taken over.
LOCKS="$REPO/data/locks"; mkdir -p "$LOCKS"
held() { [ -d "$LOCKS/$1.lock" ] && kill -0 "$(cat "$LOCKS/$1.lock/pid" 2>/dev/null)" 2>/dev/null; }
if ! mkdir "$LOCKS/v2_cycle.lock" 2>/dev/null; then
  held v2_cycle && { say "another v2 cycle is running; skipping"; exit 0; }
  rm -rf "$LOCKS/v2_cycle.lock"; mkdir "$LOCKS/v2_cycle.lock" || exit 1
fi
echo $$ > "$LOCKS/v2_cycle.lock/pid"
trap 'rm -rf "$LOCKS/v2_cycle.lock"' EXIT
# The chrome cycle kills itself after CHROME_CYCLE_TIMEOUT_MIN (75), so waiting
# 90 minutes always outlasts it.
w=0
while held chrome_cycle && [ $w -lt 5400 ]; do
  [ $w -eq 0 ] && say "chrome cycle running; waiting for it to finish"
  sleep 30; w=$((w + 30))
done

step() {
  say "start: $*"
  if uv run careerops "$@" >> "$LOG" 2>&1; then say "ok: $1"; else say "FAILED ($?): $1"; fi
}

say "=== cycle start ==="
step add-from-lists
step source --limit 0
step pipeline-sync
uv run careerops --help 2>/dev/null | grep -q "^  outcomes " && step outcomes

# One job at a time, start to finish (fit -> tailor -> submit), then the next.
# 12 per cycle: ~1 Claude call per fit-only job, ~3 per tailored job, ~7 per
# submitted job; 3 cycles x 12 stays under budget.claude_calls_per_day (150)
# with room for outcome classification.
live="$(grep -E '^CAREEROPS_ALLOW_LIVE_SUBMIT=' .env 2>/dev/null | tail -1 | cut -d= -f2 | tr -d '"' | tr 'A-Z' 'a-z')"
mode="--dry-run"; [ "$live" = "true" ] && mode="--live"
[ "$mode" = "--dry-run" ] && say "live submit off; jobs stop at 'ready'"
for i in $(seq 1 "${V2_JOBS_PER_CYCLE:-12}"); do
  [ -e "$REPO/STOP" ] && { say "STOP file present; ending cycle"; break; }
  say "next-job $i"
  uv run careerops next-job $mode >> "$LOG" 2>&1
  rc=$?
  [ $rc -eq 3 ] && { say "no more jobs to work on"; break; }
  [ $rc -ne 0 ] && { say "next-job failed ($rc)"; break; }
done
# Recruiter outreach: PREPARE only (find recruiter, write + review, queue), and only
# inside the 23:50-09:00 ET sleep window. Sending happens at 08:00 ET weekdays via
# com.example.lazyapply.outreach-send; the first 5 emails wait for approval on /outreach.
if [ -n "$(TZ=America/New_York date '+%H%M' | awk '{ t=$1+0; if (t>=2350 || t<900) print "in" }')" ]; then
  uv run careerops --help 2>/dev/null | grep -q "^  outreach-prepare " && step outreach-prepare
else
  say "outside the outreach prepare window; skipping outreach-prepare"
fi
say "=== cycle end ==="
