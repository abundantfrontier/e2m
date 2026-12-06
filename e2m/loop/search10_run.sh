#!/usr/bin/env bash
E2M_ROOT="${E2M_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
# E2M round 10 search upgrades. CPU only: no GPU, no ~/gpu.lock. Exits nonzero on any failed stage; DONE only on success.
set -uo pipefail
cd $E2M_ROOT
source .venv/bin/activate
unset E2M_R10_OUT
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES= E2M_CHECKER=v3.1 E2M_NO_DEADLINE=1
mkdir -p logs runs/search-r10
python -m e2m.loop.search10 run --workers "${R10_WORKERS:-12}" --budget-s "${R10_BUDGET:-100}" --max-hours "${R10_MAX_H:-5.5}" >>logs/search-r10.log 2>&1
rc=$?
echo "$(date --iso-8601=seconds) search10 exit rc=$rc" >>logs/search-r10.log
echo $rc > runs/search-r10/exit_code
exit $rc
