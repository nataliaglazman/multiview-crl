#!/usr/bin/env bash
# Stage 402 follow-up: recount of the agreement numbers with numpy alone. CPU only. Usage: job_recount.sh
set -euo pipefail
D=out/burden_feasibility_20261102; A=$D/adni; H=$D/stage402/why; O=$A/stage402/why/recount
mkdir -p "$O"; exec >> "$O/recount.log" 2>&1
echo "$(date -u) start on $(hostname)"; trap 'echo "FAILED line $LINENO"' ERR
[ ! -f "$O/DONE" ] || { echo "already done"; exit 0; }
(cd "$H" && sha256sum -c --quiet recount.sha256)
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python "$H/recount_why.py" "$A" --offsets "$A/stage402/why/offsets.csv" --out "$O/recount.json" --jobs 4
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/recount.json"; then echo "unexpected ID in output"; exit 1; fi
touch "$O/DONE"; echo "$(date -u) DONE"
