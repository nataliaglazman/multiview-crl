#!/usr/bin/env bash
# One CPU job, seed 1 only. Reads job_score.sh's inputs, writes only in stage402/interim_s1/.
set -euo pipefail
D=out/burden_feasibility_20261102; A=$D/adni; H=$D/stage402; O=$A/stage402/interim_s1
mkdir -p "$O"; exec >> "$O/score.log" 2>&1
echo "$(date -u) start"; trap 'echo "FAILED line $LINENO"' ERR
test -f "$A/stage402/DONE_s1"
(cd "$H" && sha256sum -c --quiet score.sha256 train.sha256 seed1.sha256)
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 THREADS=6
export PYTHONPATH=$H:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
python "$H/seed1_402.py" "$A"
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/seed1.json" "$O/by_measure_s1.csv"; then echo "unexpected ID in output"; exit 1; fi
echo "$(date -u) DONE"; touch "$O/DONE"
