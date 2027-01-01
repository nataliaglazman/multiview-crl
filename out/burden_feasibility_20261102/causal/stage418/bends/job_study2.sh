#!/bin/bash
# Stage 418, parts U2 and U3 (RULES_U2.md, RULES_U3.md): simulated studies, processors only. usage: job_study.sh PACK SHARD OF. Always exits 0.
set -uo pipefail
R=$(cd "$(dirname "$0")/../../../../../.." && pwd); X=$(cd "$(dirname "$0")/../../.." && pwd); cd "$X/causal/stage418/bends" || exit 0
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
(cd "$X" && sha256sum -c --quiet causal/stage418/bends/frozen_U2.sha256) || stop "a frozen file changed"
(cd "$X" && sha256sum -c --quiet "causal/stage418/bends/$1.sha256") || stop "the codes changed"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=16 CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$R"
echo "$(date '+%F %T') START studies $1 shard $2 of $3 on $(hostname)"
python study_U2.py run "$1" U2_runs "$2" "$3" 16 >> "runU2_$2.log" 2>&1 || stop "$(tail -n 1 "runU2_$2.log" | cut -c1-300)"
echo "$(date '+%F %T') JOB DONE"
