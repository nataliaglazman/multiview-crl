#!/bin/bash
# Stage 219 scoring (rules in causal/stage219/NOTES.md, written 15 Dec before any result): does stage 206's R keep stage
# 131's content (rule K), and where does its extra seed agreement lie (rule H)? No training. One CPU job, inside Run:ai:
#   bash out/burden_feasibility_20261102/stage219/job_s219.sh
# Writes adni/stage219/score.json (aggregates only); refuses if a file it wrote holds a subject ID.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage219
export PYTHONPATH=$D/stage219:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 219 scoring on $(hostname)"
python -c "import recon_check, batches, seed_stability, memorisation
for m in (recon_check, batches, seed_stability, memorisation):
    assert m.__file__.endswith('/stage219/' + m.__name__ + '.py'), m.__file__
print('recon_check.py and stage 184/188/189 modules from stage219')"
python "$D/stage219/recon_check.py" score "$O/score.json" --adni "$A" > "$O/logs/score.log" 2>&1
grep -E '^(loaded|same view|new subjects|gate|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/score.log" || { echo "stage 219 scoring did not finish"; exit 1; }
echo "$(date '+%F %T') stage 219 scoring DONE"
