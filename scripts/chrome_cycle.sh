#!/bin/bash
# Unattended Chrome applier (launchd com.example.lazyapply.chrome; 07:20,
# 09:30, 12:20, 14:30, 17:20). Drains the chrome apply queue with headless
# `claude -p --chrome` following the apply-chrome skill, one job at a time,
# then (at most twice a day) runs the find-jobs skill.
#
# Safety:
#   - STOP file -> nothing runs.
#   - Never overlaps itself or v2_cycle.sh (lock dirs under data/locks).
#   - Before any agent may touch a browser, a gate session whose ONLY allowed
#     tool is list_connected_browsers runs; its raw tool result is parsed in
#     Python (careerops.chrome_status). Exactly one connected browser -> go.
#     Otherwise stop and leave a notice on the local website (Needs you).
#   - Permission mode dontAsk with an explicit tool allowlist; anything not on
#     the list is denied. Never --dangerously-skip-permissions.
#   - Every claude run has a hard deadline (whole cycle: CHROME_CYCLE_TIMEOUT_MIN).
#
# Usage: scripts/chrome_cycle.sh [--dry-run]
#   --dry-run  print the commands it would run; touches no browser, writes no status.
#
# Env knobs: CHROME_CYCLE_TIMEOUT_MIN (75), CHROME_WAIT_V2_MIN (45),
#   CHROME_MODEL (default: your Claude Code default), CHROME_APPLY_BUDGET_USD (20),
#   CHROME_FIND_BUDGET_USD (4), FIND_JOBS_PER_DAY (2; 0 = off),
#   LAZY_APPLY_BROWSER_NAME (if set, the one connected browser's display name
#   must contain it).
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO" || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

LOGDIR="$REPO/data/logs"
LOG="$LOGDIR/chrome_cycle.log"
TDIR="$LOGDIR/chrome"            # full stream-json transcripts, one per claude run
LOCKS="$REPO/data/locks"
FIND_RUNS="$LOGDIR/find_jobs_runs.txt"
QUERIES="$LOGDIR/find-jobs-queries.txt"
mkdir -p "$LOGDIR" "$TDIR" "$LOCKS"

TOTAL_MIN="${CHROME_CYCLE_TIMEOUT_MIN:-75}"
WAIT_V2_MIN="${CHROME_WAIT_V2_MIN:-45}"
# On (the applicant, 2026-12-18: "use it"), from his signed-in lazy-apply profile.
FIND_PER_DAY="${FIND_JOBS_PER_DAY:-2}"
START_TS=$(date +%s)
DEADLINE=$((START_TS + TOTAL_MIN * 60))
STAMP=$(date '+%Y%m%d-%H%M%S')

say() {
  if [ $DRY -eq 1 ]; then echo "[dry-run] $*"; else echo "$(date '+%F %T') $*" >> "$LOG"; fi
}
status() {  # status STATE "detail" [--keep-notice]
  [ $DRY -eq 1 ] && { echo "[dry-run] status: $*"; return 0; }
  uv run python -m careerops.chrome_status set "$@" >> "$LOG" 2>&1
}

# ------------------------------------------------------------------ locks
pid_alive() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; }
lock_held() {  # lock_held NAME -> 0 if a live process holds it
  local d="$LOCKS/$1.lock"
  [ -d "$d" ] && pid_alive "$(cat "$d/pid" 2>/dev/null)"
}
take_lock() {  # take_lock NAME -> 0 on success
  local d="$LOCKS/$1.lock"
  if mkdir "$d" 2>/dev/null; then echo $$ > "$d/pid"; return 0; fi
  if ! lock_held "$1"; then  # stale (holder died without cleanup)
    rm -rf "$d" && mkdir "$d" 2>/dev/null && { echo $$ > "$d/pid"; return 0; }
  fi
  return 1
}
v2_running() {
  lock_held v2_cycle && return 0
  pgrep -f "scripts/v2_cycle\.sh" >/dev/null 2>&1
}

# ------------------------------------------------------------------ claude
GATE_TOOLS="mcp__claude-in-chrome__list_connected_browsers"
# Comma-separated (rules contain spaces). Absolute paths in rules start with //.
CIC=mcp__claude-in-chrome__
BROWSE_TOOLS="${CIC}list_connected_browsers,${CIC}tabs_context_mcp,${CIC}tabs_create_mcp,${CIC}tabs_close_mcp,${CIC}navigate,${CIC}read_page,${CIC}get_page_text,${CIC}find,${CIC}computer"
APPLY_TOOLS="$BROWSE_TOOLS,${CIC}form_input,${CIC}javascript_tool,${CIC}file_upload,${CIC}browser_batch,Skill(apply-chrome)"
for sub in apply-queue claim answer verify-fill review-form mark-submit-clicked record-result log-nav get-code; do
  APPLY_TOOLS="$APPLY_TOOLS,Bash(uv run careerops $sub:*)"
done
FIND_TOOLS="$BROWSE_TOOLS,Skill(find-jobs),Bash(uv run careerops add-urls:*),Read(/$QUERIES),Edit(/$QUERIES)"  # Edit rules also cover Write
# The gate may only list browsers. The runs may select ONLY the browser the applicant
# named lazy-apply (checked afterwards from the transcript); never switch.
GATE_DENY="${CIC}select_browser,${CIC}switch_browser"
DENY_TOOLS="${CIC}switch_browser"
APPLY_TOOLS="${APPLY_TOOLS:+$APPLY_TOOLS,${CIC}select_browser}"
FIND_TOOLS="$FIND_TOOLS,${CIC}select_browser"

BROWSER_CHECK='Step 0, before anything else: call mcp__claude-in-chrome__list_connected_browsers exactly once (load it with ToolSearch if it is deferred). Find the browser whose deviceId (or, if that is not a device id, name) is exactly "__BROWSER_NAME__" (ignoring case). If exactly one matches, call mcp__claude-in-chrome__select_browser with THAT browser'"'"'s deviceId before any other browser tool, and use only it. If none or more than one matches "__BROWSER_NAME__", STOP: call no other browser tool and end with the single line `RUN_STATUS: two_browsers`. If no browser is listed, end with `RUN_STATUS: no_browser`. Never select any other browser and never call switch_browser. If a browser tool later asks you to choose a browser, select the "__BROWSER_NAME__" one again, or if it is gone stop with `RUN_STATUS: two_browsers` after recording any claimed job as needs_review with --note "browser_ambiguous".'
# The browser the applicant picked for applying: the device id of the lazy-apply window he
# clicked Connect in (data/chrome_browser_device, machine-local), else a browser
# named lazy-apply. Display names are per-session labels, device ids are stable.
LAZY_APPLY_BROWSER_NAME="${LAZY_APPLY_BROWSER_NAME:-$(head -1 "$REPO/data/chrome_browser_device" 2>/dev/null)}"
export LAZY_APPLY_BROWSER_NAME="${LAZY_APPLY_BROWSER_NAME:-lazy-apply}"
BROWSER_CHECK="${BROWSER_CHECK//__BROWSER_NAME__/$LAZY_APPLY_BROWSER_NAME}"
COMMON_RULES='You run on a schedule with nobody watching: never ask a question, never wait for a reply. Where a skill says to tell the applicant something, put it in the record-result note or your final report instead. Run careerops only as `uv run careerops <subcommand> ...` from the current directory (the lazy-apply repo): no cd, no pipes, no other shell commands; anything else is denied. Close the tabs you opened before you finish.'

APPLY_PROMPT="You are the unattended lazy-apply Chrome applier.
$BROWSER_CHECK
Step 1: invoke the apply-chrome skill with the Skill tool and follow it exactly. Work ONE job at a time from \`uv run careerops apply-queue --route chrome --limit 1\` until the queue is empty, claim refuses (circuit breaker, daily cap, STOP), or something stops the run. For every job: never skip verify-fill or review-form, never type an answer that did not come from \`careerops answer\`, click Submit only after mark-submit-clicked exits 0 and only once. If you cannot save a screenshot file, leave out --screenshot and put the confirmation text in --note.
$COMMON_RULES
Finish with the skill's one-line-per-job report, then exactly one last line: \`RUN_STATUS: done <n> submitted, <n> needs_review\` or \`RUN_STATUS: stopped <short reason>\`."

FIND_PROMPT="You are the unattended lazy-apply job finder.
$BROWSER_CHECK
Step 1: invoke the find-jobs skill with the Skill tool and follow it exactly (at most 15 searches, human pace, first CAPTCHA or sign-in prompt -> stop for the day). Hand result links over as arguments: \`uv run careerops add-urls URL1 URL2 ...\` (not stdin, no printf). The query history file is $QUERIES: read it with the Read tool and rewrite it with the Write tool (it already exists).
$COMMON_RULES
Finish with the skill's one-line report, then exactly one last line: \`RUN_STATUS: done <n> searches, <n> boards added\` or \`RUN_STATUS: stopped <short reason>\`."

GATE_PROMPT='Call mcp__claude-in-chrome__list_connected_browsers exactly once (load it with ToolSearch first if it is deferred). Do not call any other browser tool. Then reply with the single word DONE.'

claude_cmd() {  # claude_cmd TOOLS ALLOWED BUDGET MODEL PROMPT -> fills CMD array
  CMD=(claude -p --chrome
       --strict-mcp-config --mcp-config '{"mcpServers":{}}'
       --setting-sources user
       --add-dir "$HOME/lazy-apply/data/resumes"
       --permission-mode dontAsk --permission-prompts none
       --tools "$1" --allowedTools "$2" --disallowedTools "${6:-$DENY_TOOLS}"
       --max-budget-usd "$3" --no-session-persistence
       --output-format stream-json --verbose)
  [ -n "$4" ] && CMD+=(--model "$4")
  CMD+=("$5")
}

run_claude() {  # run_claude PHASE MAX_SECONDS -> runs CMD, transcript at $TDIR/$STAMP-PHASE.jsonl
  local phase=$1 max=$2 out="$TDIR/$STAMP-$1.jsonl"
  local left=$((DEADLINE - $(date +%s)))
  [ "$max" -gt "$left" ] && max=$left
  if [ $DRY -eq 1 ]; then
    echo "[dry-run] $phase (timeout ${max}s) -> $out"
    printf '  '; printf '%q ' "${CMD[@]}"; printf '< /dev/null\n'
    return 0
  fi
  if [ "$max" -le 30 ]; then say "$phase: no time left in this cycle"; return 124; fi
  say "$phase: start (timeout ${max}s) -> $out"
  "${CMD[@]}" < /dev/null > "$out" 2>> "$LOG" &
  local pid=$!
  ( sleep "$max"; kill -TERM "$pid" 2>/dev/null; sleep 20; kill -KILL "$pid" 2>/dev/null ) &
  local wd=$!
  wait "$pid"; local rc=$?
  pkill -P "$wd" 2>/dev/null; kill "$wd" 2>/dev/null; wait "$wd" 2>/dev/null
  if [ $rc -eq 143 ] || [ $rc -eq 137 ]; then say "$phase: TIMED OUT after ${max}s"; return 124; fi
  say "$phase: claude exited $rc"
  return $rc
}

# ------------------------------------------------------------------ cycle
if [ -e "$REPO/STOP" ]; then say "STOP file present; skipping chrome cycle"; status skipped "STOP file present" --keep-notice; exit 0; fi

if [ $DRY -eq 0 ]; then
  if ! take_lock chrome_cycle; then say "another chrome cycle is running; skipping"; exit 0; fi
  trap 'rm -rf "$LOCKS/chrome_cycle.lock"' EXIT
  waited=0
  while v2_running; do
    if [ $waited -ge $((WAIT_V2_MIN * 60)) ]; then
      say "v2 cycle still running after ${WAIT_V2_MIN} min; skipping"
      status skipped "v2 cycle was still running" --keep-notice
      exit 0
    fi
    [ $waited -eq 0 ] && say "v2 cycle running; waiting for it to finish"
    sleep 30; waited=$((waited + 30))
  done
  DEADLINE=$(( $(date +%s) + TOTAL_MIN * 60 ))
  find "$TDIR" -name '*.jsonl' -mtime +30 -delete 2>/dev/null
fi

say "=== chrome cycle start ==="
queue_json="$(uv run careerops apply-queue --route chrome --limit 1 2>>"$LOG")"
queue_n="$(printf '%s' "$queue_json" | python3 -c 'import json,sys
try: print(len(json.load(sys.stdin)))
except Exception: print(-1)' 2>/dev/null)"
say "chrome queue: ${queue_n} ready (-1 = could not read)"

today=$(date +%F)
find_today=$(grep -c "^$today" "$FIND_RUNS" 2>/dev/null); find_today=${find_today:-0}
find_due=0
[ "$FIND_PER_DAY" -gt 0 ] && [ "$find_today" -lt "$FIND_PER_DAY" ] && find_due=1
say "find-jobs runs today: $find_today of $FIND_PER_DAY (due=$find_due)"

if [ "$queue_n" = "0" ] && [ $find_due -eq 0 ] && [ $DRY -eq 0 ]; then
  say "nothing to do"; status idle "Queue empty; find-jobs done for today" --keep-notice
  say "=== chrome cycle end ==="; exit 0
fi
if ! command -v claude >/dev/null 2>&1; then
  say "claude CLI not found on PATH"; status failed "claude CLI not found on PATH"; exit 1
fi

# Gate: nothing but list_connected_browsers.
claude_cmd "ToolSearch" "$GATE_TOOLS" "${CHROME_GATE_BUDGET_USD:-0.5}" "${CHROME_GATE_MODEL:-haiku}" "$GATE_PROMPT" "$GATE_DENY"
run_claude gate 180
if [ $DRY -eq 0 ]; then
  if ! msg="$(uv run python -m careerops.chrome_status gate "$TDIR/$STAMP-gate.jsonl" 2>>"$LOG")"; then
    say "NOTICE: $msg"
    say "=== chrome cycle end (browser check failed) ==="; exit 0
  fi
  say "browser check: $msg"
fi

[ $DRY -eq 1 ] && [ "$queue_n" = "0" ] && echo "[dry-run] (queue is empty, so the apply step below would be skipped)"
if [ "$queue_n" != "0" ] || [ $DRY -eq 1 ]; then
  claude_cmd "Skill,ToolSearch,Bash" "$APPLY_TOOLS" "${CHROME_APPLY_BUDGET_USD:-20}" "${CHROME_MODEL:-}" "$APPLY_PROMPT"
  run_claude apply $((TOTAL_MIN * 60))
  if [ $DRY -eq 0 ]; then
    msg="$(uv run python -m careerops.chrome_status finish "$TDIR/$STAMP-apply.jsonl" apply 2>>"$LOG")"; rc=$?
    say "apply: $msg"
    [ $rc -eq 10 ] && { say "NOTICE: $msg"; say "=== chrome cycle end ==="; exit 0; }
  fi
fi

if [ $find_due -eq 1 ] && [ ! -e "$REPO/STOP" ]; then
  [ $DRY -eq 0 ] && { touch "$QUERIES"; echo "$today $(date +%T)" >> "$FIND_RUNS"; }
  claude_cmd "Skill,ToolSearch,Bash,Read,Write,Edit" "$FIND_TOOLS" "${CHROME_FIND_BUDGET_USD:-4}" "${CHROME_MODEL:-}" "$FIND_PROMPT"
  run_claude find 2400
  if [ $DRY -eq 0 ]; then
    msg="$(uv run python -m careerops.chrome_status finish "$TDIR/$STAMP-find.jsonl" find-jobs 2>>"$LOG")"
    say "find-jobs: $msg"
  fi
fi
say "=== chrome cycle end ==="
