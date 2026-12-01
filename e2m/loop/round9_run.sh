#!/usr/bin/env bash
E2M_ROOT="${E2M_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
# E2M round 9: checker v3.1, training pairs from search, QLoRA fine-tune of the round-8 7B, model edits, search, audit.
# CPU stages run WITHOUT ~/gpu.lock (CUDA_VISIBLE_DEVICES=''). The GPU block (D1 train + D2 edits) waits for ~/gpu.lock
# to be ABSENT (checked every 120 s; never takes over anyone's lock), creates it atomically (noclobber) as
#   "e2m <pid> <start iso> round 9 owner=E2M cap=3.0h hard_stop=<iso>"
# holds it through D1 and D2, and removes it when the block ends (trap on EXIT/INT/TERM too).
# GPU cap: 6.0 GPU-hours for D0+D1+D2 together (raised from 3.0 on Nov 28 at Boyd's request), hard stop = lock time + cap.
# D0 pilot <= 0.6 h; D1 full <= 1.5 h only if the pilot gate passes; D2 gets what is left (up to 5 passes of rising k).
# Gate rule: if v3.1 does not reject all 19 known-wrong round-7 wins and both round-8 audit failures (or rejects an
# equivalent pair), stop after B (no training data, no GPU).
# Pause: touch round9.hold -> stages stop at their next boundary (the GPU block releases the lock); rm to resume.
# Ends with logs/round9.done (written by the summary), which the auto-sync watcher publishes.
set -uo pipefail
ROOT=${R9_ROOT:-$E2M_ROOT}
cd "$ROOT"
source "$ROOT/.venv/bin/activate"
export PYTHONUNBUFFERED=1 E2M_NO_DEADLINE=1 E2M_CHECKER=v3.1
export E2M_HOLD_FILE=${R9_HOLD:-$ROOT/round9.hold}
export E2M_R8_OUT=${R9_OUT:-$ROOT/runs/round9}
PIPE=$E2M_R8_OUT
HOURS=$PIPE/gpu_hours.jsonl
LOCK=${R9_LOCK:-$HOME/gpu.lock}
HOLD=$E2M_HOLD_FILE
POLL=${R9_POLL:-120}
W=${R9_WORKERS:-6}
GPU_CAP_H=${R9_GPU_CAP_H:-6.0}
TRAIN_CAP_H=${R9_TRAIN_H:-1.5}
PILOT_CAP_H=${R9_PILOT_H:-0.6}
DATA_H=${R9_DATA_H:-1.25}
SEARCH_H=${R9_SEARCH_H:-1.5}
LOG=${R9_LOG:-$ROOT/logs/round9-pipeline.log}
mkdir -p "$PIPE/stages" "$ROOT/logs"
exec >>"$LOG" 2>&1
echo "$$" >"$PIPE/pipeline.pid"
log(){ echo "$(date --iso-8601=seconds) [round9] $*"; }

own_lock(){ [ -f "$LOCK" ] && [ "$(awk '{print $1" "$2}' "$LOCK")" = "e2m $$" ]; }
release_lock(){ if own_lock; then rm -f "$LOCK"; log "released gpu.lock"; fi; }
on_exit(){ rc=$?; release_lock; log "pipeline exit rc=$rc"; }
trap on_exit EXIT
trap 'log "signal; stopping"; [ -n "${CHILD:-}" ] && kill -TERM "$CHILD" 2>/dev/null; wait "${CHILD:-}" 2>/dev/null; exit 143' INT TERM

rec(){  # name seconds rc gpu
  python -c "import json,sys;print(json.dumps({'name':sys.argv[1],'seconds':float(sys.argv[2]),'ok':sys.argv[3]=='0','code':int(sys.argv[3]),'gpu':sys.argv[4]=='1','ts':sys.argv[5]}))" "$1" "$2" "$3" "$4" "$(date --iso-8601=seconds)" >>"$HOURS"
}
wait_hold(){ if [ -f "$HOLD" ]; then release_lock; log "hold file present; waiting"; while [ -f "$HOLD" ]; do sleep 30; done; log "hold cleared"; fi; }

cstage(){  # name cap_h cmd...   CPU only, no lock; resume-safe
  local name=$1 cap=$2; shift 2; local sd=$PIPE/stages/$name; mkdir -p "$sd"
  while true; do
    if [ -f "$sd/exit" ] && [ "$(cat "$sd/exit")" = "0" ]; then log "stage $name already ok; skip"; return 0; fi
    wait_hold
    echo "$name" >"$PIPE/stage.txt"
    log "stage start $name (CPU, no lock, cap ${cap} h): $*"; local t0; t0=$(date +%s)
    CUDA_VISIBLE_DEVICES="" timeout --signal=TERM --kill-after=120 "$(python -c "import sys;print(int(float(sys.argv[1])*3600)+900)" "$cap")" "$@" >>"$sd/log" 2>&1 &
    local child=$!; CHILD=$child; echo $child >"$sd/pid"; wait $child; local rc=$?; CHILD=
    echo $rc >"$sd/exit"; rec "$name" "$(( $(date +%s) - t0 ))" "$rc" 0
    log "stage end $name rc=$rc elapsed_s=$(( $(date +%s) - t0 ))"
    if [ "$rc" = 3 ] && [ -f "$HOLD" ]; then continue; fi
    return $rc
  done
}

gpu_mem_mib(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
take_lock(){  # wait for an ABSENT lock, create it atomically; never replace anyone's lock
  local last=0
  while true; do
    if own_lock; then return 0; fi
    if [ -f "$HOLD" ]; then sleep 30; continue; fi
    if [ -e "$LOCK" ]; then
      if [ $(( $(date +%s) - last )) -ge 1800 ]; then
        holder=$(awk '{print $2}' "$LOCK" 2>/dev/null); alive=dead; ps -p "$holder" >/dev/null 2>&1 && alive=live
        log "gpu.lock present ($alive holder): $(head -c 160 "$LOCK"); waiting (re-check every ${POLL} s)"; last=$(date +%s)
      fi
      sleep "$POLL"; continue
    fi
    local now; now=$(date --iso-8601=seconds)
    local left; left=$(python -c "import sys;print(max(0.0,float(sys.argv[1])-float(sys.argv[2])))" "$GPU_CAP_H" "$(used_h)")
    local hs; hs=$(date --iso-8601=seconds -d "@$(python -c "import sys,time;print(int(time.time()+float(sys.argv[1])*3600))" "$left")")
    if ( set -C; echo "e2m $$ $now round 9 owner=E2M cap=${GPU_CAP_H}h hard_stop=$hs" >"$LOCK" ) 2>/dev/null; then
      log "took gpu.lock atomically: $(cat "$LOCK")"
      local w=0 mem
      while mem=$(gpu_mem_mib); [ -n "$mem" ] && [ "$mem" -gt 3000 ]; do
        if [ $w -ge 600 ]; then log "GPU still has ${mem} MiB in use 10 min after the lock freed; releasing and waiting"; release_lock; sleep "$POLL"; continue 2; fi
        [ $(( w % 120 )) -eq 0 ] && log "GPU memory in use ${mem} MiB; waiting for it to drop below 3000"
        sleep 20; w=$(( w + 20 ))
      done
      return 0
    fi
    log "lost the race for gpu.lock; waiting"; sleep "$POLL"
  done
}
used_h(){ python - "$HOURS" <<'PY'
import json,sys,os
p=sys.argv[1]; t=0.0
if os.path.exists(p):
    for l in open(p):
        if l.strip():
            d=json.loads(l)
            if d.get("gpu"): t+=d["seconds"]
print(f"{t/3600:.4f}")
PY
}
gsub(){  # name subcap_h margin_h cmd...   inside the GPU block (lock held); counts toward the 3.0 h cap
  local name=$1 sub=$2 margin=$3; shift 3; local sd=$PIPE/stages/$name; mkdir -p "$sd"
  if [ -f "$sd/exit" ] && [ "$(cat "$sd/exit")" = "0" ]; then log "stage $name already ok; skip"; return 0; fi
  local left; left=$(python -c "import sys;print(f'{max(0.0,float(sys.argv[1])-float(sys.argv[2])):.3f}')" "$GPU_CAP_H" "$(used_h)")
  local cap; cap=$(python -c "import sys;print(f'{min(float(sys.argv[1]),float(sys.argv[2])):.3f}')" "$left" "$sub")
  if ! python -c "import sys;sys.exit(0 if float(sys.argv[1])>=0.05 else 1)" "$cap"; then
    log "stage $name skipped: gpu-hour cap (left $left)"; echo skipped >"$sd/exit"; return 0; fi
  own_lock || { log "stage $name: lock not ours; refusing"; return 1; }
  echo "$name" >"$PIPE/stage.txt"
  # hard stop: the command is killed when the remaining cap runs out (soft stop inside at --max-hours = cap - margin;
  # D2's 0.25 h margin leaves time to finish pending CPU acceptance checks before the hard stop)
  local soft; soft=$(python -c "import sys;print(f'{max(0.05,float(sys.argv[1])-float(sys.argv[2])):.3f}')" "$cap" "$margin")
  log "stage start $name (GPU, lock held, cap_h=$cap, soft stop $soft h, used so far $(used_h) h): $* --max-hours $soft"
  local t0; t0=$(date +%s.%N)
  CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM --kill-after=60 "$(python -c "import sys;print(int(float(sys.argv[1])*3600))" "$cap")" "$@" --max-hours "$soft" >>"$sd/log" 2>&1 &
  local child=$!; CHILD=$child; echo $child >"$sd/pid"; wait $child; local rc=$?; CHILD=
  local secs; secs=$(python -c "import sys,time;print(round(time.time()-float(sys.argv[1]),2))" "$t0")
  echo $rc >"$sd/exit"; rec "$name" "$secs" "$rc" 1
  log "stage end $name rc=$rc elapsed_s=$secs used_gpu_h=$(used_h)"
  return $rc
}

log "round9 pipeline start pid=$$ out=$PIPE workers=$W gpu_cap_h=$GPU_CAP_H train_cap_h=$TRAIN_CAP_H data_h=$DATA_H search_h=$SEARCH_H lock=$LOCK checker=$E2M_CHECKER"
FAIL=0
if [ -z "${R9_ONLY_E:-}" ]; then
cstage A-gate 1.5 python -u -m e2m.loop.round9 gate --workers 8 || { log "stage A failed; stopping"; exit 1; }
GATE=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['pass'])" "$PIPE/diff_selftest.json" 2>/dev/null || echo False)
log "checker v3.1 gate pass=$GATE"
if [ "$GATE" != True ]; then
  cstage B-revalidate 1.5 python -u -m e2m.loop.round9 revalidate --workers "$W" --max-hours 1.5 || true
  log "gate failed: stopping after B (no training data, no GPU)"
else
  # B (bars under v3.1, 4 workers) runs alongside T (train-task search, W workers) and the val-log pairs
  # B (bars under v3.1) then the val pairs from round 7-8 logs run in the background (4 workers) alongside T
  # (train-task search, W workers); both finish before the GPU block starts
  ( cstage B-revalidate 2.0 python -u -m e2m.loop.round9 revalidate --workers 4 --max-hours 2.0
    cstage T-vallogs 1.0 python -u -m e2m.loop.round9 val_logs --workers 4 || log "stage T-vallogs rc!=0" ) &
  BPID=$!
  cstage T-data "$DATA_H" python -u -m e2m.loop.round9 data --workers "$W" --max-hours "$DATA_H" --n-tasks 200 --goal-s 70 || log "stage T rc!=0; continuing with what was logged"
  log "waiting for B-revalidate + T-vallogs (pid $BPID)"; wait $BPID
  cstage P-pairs 0.5 python -u -m e2m.loop.round9 pairs || { log "no training pairs; stopping before the GPU"; exit 1; }
  [ "$(cat "$PIPE/stages/B-revalidate/exit" 2>/dev/null)" = 0 ] || { log "B-revalidate failed; stopping before the GPU"; exit 1; }
  # ---------------- GPU block: D1 train + D2 edits under one lock hold, 3.0 GPU-hour cap
  while true; do
    if [ -f "$PIPE/stages/D2-edits/exit" ]; then break; fi
    wait_hold
    log "GPU block: waiting for ~/gpu.lock to be absent (poll ${POLL} s)"
    take_lock
    # D0 pilot gate: short QLoRA pilot vs the untrained 7B on val (>= +10 pp assemble+test and >= 1.5x qualifying val task-goals)
    gsub D0-pilot "$PILOT_CAP_H" 0.05 python -u -m e2m.loop.round9_gpu train --pilot; rcp=$?
    if [ $rcp = 3 ] && [ -f "$HOLD" ]; then rm -f "$PIPE/stages/D0-pilot/exit"; release_lock; continue; fi
    PILOT=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['pass'])" "$ROOT/runs/r9-lora-pilot/pilot.json" 2>/dev/null || echo False)
    log "pilot gate pass=$PILOT"
    UNTR=""
    if [ "$PILOT" = True ]; then
      gsub D1-train "$TRAIN_CAP_H" 0.05 python -u -m e2m.loop.round9_gpu train; rc1=$?
      if [ $rc1 = 3 ] && [ -f "$HOLD" ]; then rm -f "$PIPE/stages/D1-train/exit"; release_lock; continue; fi
      [ -f "$ROOT/runs/r9-lora/adapter/adapter_config.json" ] || { log "no adapter after D1 (rc=$rc1); D2 runs the untrained model"; UNTR=--untrained; }
    else
      log "pilot did not beat the untrained 7B: skipping the full fine-tune; the rest of the GPU budget goes to D2 inference with the untrained 7B"
      mkdir -p "$PIPE/stages/D1-train"; echo skipped >"$PIPE/stages/D1-train/exit"; UNTR=--untrained
    fi
    echo "${UNTR:---tuned}" >"$PIPE/model_kind.txt"
    gsub D2-edits "$GPU_CAP_H" 0.25 python -u -m e2m.loop.round9_gpu edits --k 8 --rounds 1 --workers 6 --passes 5 $UNTR; rc2=$?
    [ $rc2 = 0 ] || { FAIL=1; log "D2-edits rc=$rc2 (partial results; the summary must say so)"; }
    if [ $rc2 = 3 ] && [ -f "$HOLD" ]; then rm -f "$PIPE/stages/D2-edits/exit"; release_lock; continue; fi
    release_lock
    break
  done
  release_lock
  log "GPU block done: used_gpu_h=$(used_h)"
  cstage F-search "$SEARCH_H" python -u -m e2m.loop.round9 search --workers 8 --max-hours "$SEARCH_H" || log "stage F rc!=0; continuing"
fi
fi  # end of stages A-F (skipped when R9_ONLY_E=1: audit/summary rerun on CPU only, no GPU, no lock)
release_lock
# E1 audit (resumable, rows appended per task) then E2 summary. A nonzero stage (including a timeout, rc=124) makes the
# pipeline exit nonzero and the done file is NOT written (the summary writes it only when the audit is complete).
cstage E-audit "${R9_AUDIT_H:-6.0}" python -u -m e2m.loop.round9 audit --workers "${R9_AUDIT_W:-6}" --max-hours "${R9_AUDIT_H:-6.0}"; rca=$?
[ $rca = 0 ] || { FAIL=1; log "E-audit rc=$rca: audit incomplete or failed"; rm -f "$PIPE/stages/E-audit/exit"; }
cstage E-summary 1.0 python -u -m e2m.loop.round9 summary --workers 4 ${R9_NO_DONE:+--no-done}; rcs=$?
if [ $rcs = 0 ] && [ $rca = 0 ]; then log "round9 complete gpu_hours=$(used_h)"; else FAIL=1; rm -f "$PIPE/stages/E-summary/exit"; log "round9 NOT complete (audit rc=$rca, summary rc=$rcs); no done file"; fi
echo done >"$PIPE/stage.txt"
exit $FAIL
