#!/bin/bash
# Stage 204 scoring (rules in causal/stage204/NOTES.md, written 14 Dec before any result): stage 184's seed agreement at
# every 2,000 steps from stage 193's checkpoint exports. One CPU job, run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage204/job_s204.sh
# Writes adni/stage204/score.json (aggregates only); refuses if a file it wrote holds a subject ID.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage204
export PYTHONPATH=$D/stage204:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 204 scoring on $(hostname)"
python -c "import agree_curve, batches, seed_stability
for m in (agree_curve, batches, seed_stability):
    assert m.__file__.endswith('/stage204/' + m.__name__ + '.py'), m.__file__
print('agree_curve.py and stage 184/189 modules from stage204')"
python "$D/stage204/agree_curve.py" score "$O/score.json" --exports "$A/stage193/exports" \
    --score193 "$A/stage193/score.json" > "$O/logs/score.log" 2>&1
grep -E '^(group|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 204 scoring DONE"
