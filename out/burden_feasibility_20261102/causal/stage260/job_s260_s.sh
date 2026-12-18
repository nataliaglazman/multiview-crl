#!/bin/bash
# Stage 260 part S (rules in causal/stage260/NOTES.md, written 18 Dec before any result): one CPU job, seeds260.py score
# over the 512-unit exports (E512 and P512 from stage 251, c512 from stage 150, ae512 from stage 175), with stage 184's
# 64-unit and stage 188's 20-unit codes as gates. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage260/job_s260_s.sh
# Writes adni/stage260/seeds.json (aggregates only); refuses if any file it wrote holds a subject ID.
# Stage 251's job_s251_score.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage260
export PYTHONPATH=$D/stage260:$D/stage222:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 260 part S on $(hostname)"
python -c "import seeds260, seed_stability, memorisation
assert seeds260.__file__.endswith('/stage260/seeds260.py'), seeds260.__file__
for m in (seed_stability, memorisation):
    assert m.__file__.endswith('/stage222/' + m.__name__ + '.py'), m.__file__
print('seeds260.py from stage260; the measures from stage222')"
python "$D/stage260/seeds260.py" score "$O/seeds.json" --adni "$A" > "$O/logs/seeds.log" 2>&1
grep -E '^(loaded|memorisation|SCORE)' "$O/logs/seeds.log" | cut -c1-200 || true
for f in "$O/seeds.json" "$O/logs/seeds.log"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/seeds.log" || { echo "stage 260 part S did not finish"; exit 1; }
echo "$(date '+%F %T') stage 260 part S DONE"
