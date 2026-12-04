#!/bin/bash
# Stage 118's untrained twins inside one Run:ai A100 job (rules in HANDOFF section 6, written 4 Dec about 00:30): each
# wide run's architecture at its own initialization (64 and 256 units, seeds 42, 1 and 2), built with stage 112's
# adni_anchors.py floor (da8b2c4ebbc8, the copy that built stage 112's twins) into adni/stage118/floors. A twin that
# exists is reused. The twins stay on the cluster.
#   bash out/burden_feasibility_20261102/stage118/job_s118_twins.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage118
export PYTHONPATH=$D/stage112:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/floors"
echo "$(date '+%F %T') stage 118 twins on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
runs=()
for w in 64 256; do
    for s in 42 1 2; do
        r=$A/runs/adni_codebatch_predict1_c${w}_20k_s$s
        test -f "$r/report.json" || { echo "missing $r"; exit 1; }
        runs+=("$r")
    done
done
python "$D/stage112/adni_anchors.py" floor "$O/floors" "${runs[@]}"
echo "$(date '+%F %T') stage 118 twins DONE"
