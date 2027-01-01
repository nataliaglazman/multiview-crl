#!/bin/bash
# Stage 288's interim scoring (causal/stage288/NOTES.md, "Interim read", written 21 Dec before it ran; the user: "Score
# the rest now"): job_s288_score.sh's steps, unchanged, writing to adni/stage288/interim/ instead of adni/stage288/, so
# the final scoring job and its files are untouched. score288.py scores every export present when it starts (the two
# runs Run:ai moved at 16:48 are not exported yet); interim288.py on the PC holds 256 and 128 units out of the read.
# Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage288/job_s288_interim.sh
# Writes adni/stage288/interim/score.json, finals.txt and logs/score.log (aggregates only); refuses if any holds a
# subject ID.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage288/interim
SCORE_SHA=ad4a01d71ae4
[ "$(sha256sum $D/stage288/score288.py | cut -c1-12)" = "$SCORE_SHA" ] \
    || { echo "REFUSED: stage288/score288.py is not the checked $SCORE_SHA"; exit 2; }
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 288 interim scoring on $(hostname); score288.py $SCORE_SHA"
: > "$O/finals.txt"
for w in 512 256 128 64 32 16 8; do
    for s in 42 1 2; do
        run=adni_n4_96_codebatch_predict0_c${w}_20k_j3_aeenc_scanonly_s$s
        if [ "$w" = 512 ]; then job=$A/logs/stage267_R_s$s.log; else job=$A/logs/stage288_c${w}_s$s.log; fi
        if [ -f "$job" ]; then
            { grep -E '^gpu ' "$job" | tail -n 1 || true; } | cut -c1-120 | sed "s/^/$run: /" >> "$O/finals.txt"
        fi
        [ -f "$A/logs/$run.log" ] || { echo "no log: $A/logs/$run.log (that run is left out)"; continue; }
        { grep -E '^step +(0|50|[0-9]*000) ' "$A/logs/$run.log" | grep -v rebuilt || true; } | cut -c1-240 \
            | sed "s/^/$run: /" >> "$O/finals.txt"
        { grep -E '^input: the scan alone' "$A/logs/$run.log" || true; } | cut -c1-240 | sed "s/^/$run: /" >> "$O/finals.txt"
    done
done
SCORE_PATH=$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage90:$D:$D/stage288:out/regional_pilot_20261028/shim:.
PYTHONPATH=$SCORE_PATH python -c "import score288, seeds260, memorisation, seed_stability, score251
import retrain, width, adni_anchors, own_parts, shared_measures, code_to_code
assert score288.__file__.endswith('/stage288/score288.py'), score288.__file__
assert seeds260.__file__.endswith('/stage260/seeds260.py'), seeds260.__file__
for m in (memorisation, seed_stability):
    assert m.__file__.endswith('/stage222/' + m.__name__ + '.py'), m.__file__
assert score251.__file__.endswith('/stage251/score251.py'), score251.__file__
for m in (retrain, width, adni_anchors, own_parts, shared_measures, code_to_code):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
print('score288 from stage288; seeds260 from stage260; memorisation and seed_stability from stage222; score251 from '
      'stage251; the readout from stage187')"
echo "$(date '+%F %T') scoring"
PYTHONPATH=$SCORE_PATH python "$D/stage288/score288.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E '^(curves|loaded|losses|memorisation|anatomy|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O/finals.txt" "$O"/logs/*.log; do
    if [ -f "$f" ] && grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/score.log" || { echo "stage 288 interim scoring did not finish"; exit 1; }
echo "$(date '+%F %T') stage 288 interim scoring DONE"
