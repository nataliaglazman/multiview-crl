#!/bin/bash
# Stage 182 inside one CPU-only Run:ai job (rules in causal/stage182/NOTES.md, written 11 Dec before any ADNI result):
# FastICA on each 2 mm code (contrastive and autoencoder, 20 units, seeds 42, 1, 2) and on the 1 mm contrastive pair
# (seeds 1, 2), compared across seeds against random rotations. ica_stability.py beside this script. Only score.json and
# the logs (aggregates over subjects) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage182/job_s182.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage182
export PYTHONPATH=$D/stage182:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 182 on $(hostname)"
python -c "import ica_stability as S
assert S.__file__.endswith('/stage182/ica_stability.py'), S.__file__
print('ica_stability.py from stage182')"
python "$D/stage182/ica_stability.py" score "$O/score.json" --exports20 "$A/stage131/exports" --ae20 "$A/stage157" \
    --exports1 "$A/stage157/exports" > "$O/logs/score.log" 2>&1
grep -E " count |^SCORE" "$O/logs/score.log" | cut -c1-300 || true
for f in "$O/score.json" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 182 DONE"
