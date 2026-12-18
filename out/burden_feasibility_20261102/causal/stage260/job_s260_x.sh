#!/bin/bash
# Stage 260 part X (rules in causal/stage260/NOTES.md, written 18 Dec 12:39 before any result): one CPU job,
# matched260.py score over the exports of E20 (stage 222), E512 (stage 251), C20 (stage 131), c512 (stage 150), with
# ae20, ae512 and CV described. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage260/job_s260_x.sh
# Writes adni/stage260/matched.json (aggregates only); refuses if any file it wrote holds a subject ID.
# Part S's job_s260_s.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage260
export PYTHONPATH=$D/stage260:$D/stage222:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 260 part X on $(hostname)"
python -c "import matched260, seeds260, seed_stability, memorisation
for m in (matched260, seeds260):
    assert m.__file__.endswith('/stage260/' + m.__name__ + '.py'), m.__file__
for m in (seed_stability, memorisation):
    assert m.__file__.endswith('/stage222/' + m.__name__ + '.py'), m.__file__
print('matched260.py and seeds260.py from stage260; the measures from stage222')"
python "$D/stage260/matched260.py" score "$O/matched.json" --adni "$A" > "$O/logs/matched.log" 2>&1
grep -E '^(loaded|SCORE)' "$O/logs/matched.log" | cut -c1-200 || true
for f in "$O/matched.json" "$O/logs/matched.log"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/matched.log" || { echo "stage 260 part X did not finish"; exit 1; }
echo "$(date '+%F %T') stage 260 part X DONE"
