#!/usr/bin/env bash
# Stage 402 follow-up: do larger patches add to the ordinary code (BIGGER.md)? CPU only, saved files.
set -euo pipefail
seed=${1:?seed}; D=out/burden_feasibility_20261102; A=$D/adni; H=$D/stage402; O=$A/stage402/why/bigger_s$seed
mkdir -p "$O"; exec >> "$O/bigger.log" 2>&1
echo "$(date -u) start on $(hostname)"; trap 'echo "FAILED line $LINENO"' ERR
[ ! -f "$O/DONE" ] || { echo "already done"; exit 0; }
test -f "$A/stage402/why/s$seed/features.npz"
(cd "$H/why" && sha256sum -c --quiet why.sha256 bigger.sha256); (cd "$H" && sha256sum -c --quiet score.sha256)
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
export PYTHONPATH=$H/why:$H:$D/stage276:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
python "$H/why/bigger402.py" "$A" --seed "$seed" --out "$O"
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/bigger.json" "$O/by_measure.csv"; then echo "unexpected ID in output"; exit 1; fi
touch "$O/DONE"; echo "$(date -u) DONE bigger"
