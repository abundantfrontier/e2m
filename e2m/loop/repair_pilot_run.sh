#!/usr/bin/env bash
E2M_ROOT="${E2M_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
# E2M repair-loop pilot. GPU stage (baseline k, repair attempts, equal-budget extras) holds ~/gpu.lock (created atomically, never
# takes over another bot's lock, removed on exit). CPU stages (v3.1 verify, audit, summary) run after the lock is released.
set -uo pipefail
ROOT=$E2M_ROOT
cd "$ROOT"; source .venv/bin/activate
export PYTHONUNBUFFERED=1 E2M_NO_DEADLINE=1 E2M_CHECKER=v3.1
LOG=$ROOT/logs/repair-pilot.log
mkdir -p "$ROOT/logs" "$ROOT/runs/repair-pilot"
exec >>"$LOG" 2>&1
LOCK=$HOME/gpu.lock
log(){ echo "$(date --iso-8601=seconds) [repair-pilot-run] $*"; }
own_lock(){ [ -f "$LOCK" ] && [ "$(awk '{print $1" "$2}' "$LOCK")" = "e2m $$" ]; }
release(){ if own_lock; then rm -f "$LOCK"; log "released gpu.lock"; fi; }
trap 'rc=$?; release; log "exit rc=$rc"' EXIT
START=$(date --iso-8601=seconds)
EST=$(date -d '+2 hours' '+%a %b %-d %-I:%M %p %Z'); HARD=$(date -d '+2 hours 40 minutes' --iso-8601=seconds)
( set -o noclobber; echo "e2m $$ $START repair-loop pilot (untrained 7B, held-out edits + repair) owner=E2M est_end=$EST hard_stop=$HARD" >"$LOCK" ) 2>/dev/null \
  || { log "gpu.lock exists ($(cat "$LOCK" 2>/dev/null)); not starting"; exit 4; }
log "took gpu.lock at $START"
echo "$START" > "$ROOT/runs/repair-pilot/gpu_start.txt"
python -m e2m.loop.repair_pilot gpu; rc=$?
echo "$(date --iso-8601=seconds)" > "$ROOT/runs/repair-pilot/gpu_end.txt"
release
log "gpu stage rc=$rc"
export CUDA_VISIBLE_DEVICES=''
fail=$rc
python -m e2m.loop.repair_pilot verify || fail=$?
python -m e2m.loop.repair_pilot summary || fail=$?
log "all stages finished fail=$fail"
[ "$fail" = 0 ] && touch "$ROOT/logs/repair-pilot.done"
exit $fail
