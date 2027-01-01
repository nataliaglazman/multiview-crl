#!/usr/bin/env bash
# Stage 402 follow-up, second job: CPU, reads the 253 measures from what job_collect.sh saved. Usage: job_read.sh SEED
set -euo pipefail
seed=${1:?seed}; D=out/burden_feasibility_20261102; A=$D/adni; H=$D/stage402; O=$A/stage402/why/s$seed
exec >> "$O/read.log" 2>&1
echo "$(date -u) start on $(hostname)"; trap 'echo "FAILED line $LINENO"' ERR
[ ! -f "$O/DONE_read" ] || { echo "already done"; exit 0; }
test -f "$O/gpu.json"
(cd "$H/why" && sha256sum -c --quiet why.sha256); (cd "$H" && sha256sum -c --quiet score.sha256)
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 THREADS=6
export PYTHONPATH=$H/why:$H:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
python "$H/why/read402.py" "$A" --seed "$seed" --out "$O"
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/read.json" "$O/by_measure.csv"; then echo "unexpected ID in output"; exit 1; fi
touch "$O/DONE_read"; echo "$(date -u) DONE read"
