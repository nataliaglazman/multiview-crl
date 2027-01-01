#!/usr/bin/env bash
# Stage 402 follow-up, first job: one GPU, saved networks only, nothing is trained. Usage: job_collect.sh SEED
set -euo pipefail
seed=${1:?seed}; D=out/burden_feasibility_20261102; A=$D/adni; H=$D/stage402; O=$A/stage402/why/s$seed
mkdir -p "$O"; exec >> "$O/collect.log" 2>&1
echo "$(date -u) start on $(hostname)"; trap 'echo "FAILED line $LINENO"' ERR
[ ! -f "$O/gpu.json" ] || { echo "already done"; exit 0; }
test -f "$A/stage402/DONE_s$seed"
(cd "$H/why" && sha256sum -c --quiet why.sha256); (cd "$H" && sha256sum -c --quiet train.sha256)
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
export PYTHONPATH=$H/why:$H:$D/stage276:$D/stage90:$D:out/regional_pilot_20261028/shim:.
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python "$H/why/collect402.py" "$A" --seed "$seed" --out "$O" --offsets "$A/stage402/why/offsets.csv"
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/gpu.json"; then echo "unexpected ID in output"; exit 1; fi
echo "$(date -u) DONE collect"
