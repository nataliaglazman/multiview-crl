#!/bin/bash
# Stage 106 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 1 Dec about 22:30 before any result).
# No training and no GPU. Reads stage 90's exports, the bank's manifest and stage 105's table in place, and writes only
# aggregates: adni/stage106/audit.json and summary.txt (curves, intervals, accuracies, counts; nothing per subject).
#   bash out/burden_feasibility_20261102/stage106/job_s106.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage106
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O"
echo "$(date '+%F %T') stage 106 on $(hostname), $(nproc) cores"
test -f "$A/stage105/anchors.csv" || { echo "no table at $A/stage105/anchors.csv"; exit 1; }
test ! -e "$O/audit.json" || { echo "$O/audit.json exists already"; exit 1; }
python "$D/stage106/adni_audit.py" audit "$O/audit.json.part" --exports "$A/stage90" \
    --manifest "$A/bank_n4_64/manifest.csv" --anchors "$A/stage105/anchors.csv" --jobs 8
mv "$O/audit.json.part" "$O/audit.json"
python "$D/stage106/adni_audit.py" read "$O/audit.json" > "$O/summary.txt"
cat "$O/summary.txt"
echo "$(date '+%F %T') stage 106 DONE"
