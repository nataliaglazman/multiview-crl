#!/bin/bash
# Stage 288 scoring (rules in causal/stage288/NOTES.md, written 21 Dec before any of its runs or code): one CPU job after
# the training jobs. Writes finals.txt (each contrastive run's GPU, its step-50 and step-20,000 training lines and its
# evaluations; stage 267's R logs for the 512-unit rung), then score288.py score: the contrastive codes at each run's
# stopping point and at step 20,000 (stage 272's exports for 512 units), the autoencoders (stage 175's for 512 and 64),
# the losses, memorisation, agreement and anatomy. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage288/job_s288_score.sh
# Writes adni/stage288/score.json and finals.txt (aggregates only); refuses if any file it wrote holds a subject ID.
# Stage 272's job_s272.sh (its scoring half), adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage288
SCORE_SHA=ad4a01d71ae4
[ "$(sha256sum $D/stage288/score288.py | cut -c1-12)" = "$SCORE_SHA" ] \
    || { echo "REFUSED: stage288/score288.py is not the checked $SCORE_SHA"; exit 2; }
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 288 scoring on $(hostname); score288.py $SCORE_SHA"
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
for f in "$O/score.json" "$O/finals.txt" "$O"/curves/*.json "$O"/logs/*.log "$O/ae_losses.json"; do
    if [ -f "$f" ] && grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/score.log" || { echo "stage 288 scoring did not finish"; exit 1; }
echo "$(date '+%F %T') stage 288 scoring DONE"
