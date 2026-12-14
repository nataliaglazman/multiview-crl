#!/bin/bash
# Stage 188 inside one CPU-only Run:ai job (rules in causal/stage188/NOTES.md, written 11 Dec before any ADNI result):
# for each 2 mm code (contrastive and autoencoder, 20 units, seeds 42, 1, 2) and the 1 mm contrastive pair (seeds 1, 2),
# the part of each seed's code that the other seeds do not predict, and its agreement between the views among training
# subjects and among new subjects. memorisation.py beside this script. Only score.json and the logs (aggregates over
# subjects) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage188/job_s188.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage188
export PYTHONPATH=$D/stage188:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 188 on $(hostname)"
python -c "import memorisation as M
assert M.__file__.endswith('/stage188/memorisation.py'), M.__file__
print('memorisation.py from stage188')"
python "$D/stage188/memorisation.py" score "$O/score.json" --exports20 "$A/stage131/exports" --ae20 "$A/stage157" \
    --exports1 "$A/stage157/exports" > "$O/logs/score.log" 2>&1
grep -E " seed |^SCORE" "$O/logs/score.log" | cut -c1-300 || true
for f in "$O/score.json" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 188 DONE"
