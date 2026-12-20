#!/bin/bash
# Stage 273 scoring (rules in causal/stage273/NOTES.md): one CPU job. score273.py score reads H (this stage) with its
# step-10,000 exports, R (stage 267, the reference) with its step-10,000 exports, E512 (stage 251, described) and ae512
# (stage 175, gate A). Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage273/job_s273_score.sh
# Writes adni/stage273/score.json and finals.txt (aggregates only); refuses if any file it wrote holds a subject ID.
# Stage 267's job_s267_score.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage273
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 273 scoring on $(hostname)"
# The measures: stage 260 S's seeds260.py with stage 222's memorisation.py and seed_stability.py; stage 251's
# score251.py with stage 187's readout. This stage's folder comes after the root so that every other import resolves as
# in stages 251, 260 and 267.
SCORE_PATH=$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage90:$D:$D/stage273:out/regional_pilot_20261028/shim:.
PYTHONPATH=$SCORE_PATH python -c "import score273, seeds260, memorisation, seed_stability, score251
import retrain, width, adni_anchors, own_parts, shared_measures, code_to_code
assert score273.__file__.endswith('/stage273/score273.py'), score273.__file__
assert seeds260.__file__.endswith('/stage260/seeds260.py'), seeds260.__file__
for m in (memorisation, seed_stability):
    assert m.__file__.endswith('/stage222/' + m.__name__ + '.py'), m.__file__
assert score251.__file__.endswith('/stage251/score251.py'), score251.__file__
for m in (retrain, width, adni_anchors, own_parts, shared_measures, code_to_code):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
print('score273 from stage273; seeds260 from stage260; memorisation and seed_stability from stage222; score251 from '
      'stage251; the readout from stage187')"
: > "$O/finals.txt"
# H: each job's GPU, its hybrid line and its step lines at 0, 50, 10,000 and 20,000 (gate L, described); R's and E512's
# step lines at 50 and 20,000 (described).
for s in 42 1 2; do
    run=adni_n4_96_codebatch_predict0_c512_20k_j3_cmapenc_scanonly_s$s
    if [ -f "$A/logs/stage273_H_s$s.log" ]; then
        { grep -E '^gpu ' "$A/logs/stage273_H_s$s.log" | tail -n 1 || true; } | cut -c1-120 \
            | sed "s/^/$run: /" >> "$O/finals.txt"
    fi
    if [ -f "$A/logs/$run.log" ]; then
        { grep -E '^step +(0|50|10000|20000) ' "$A/logs/$run.log" | grep -v rebuilt || true; } | cut -c1-240 \
            | sed "s/^/$run: /" >> "$O/finals.txt"
        { grep -E "^backbone: C's map" "$A/logs/$run.log" || true; } | cut -c1-240 | sed "s/^/$run: /" >> "$O/finals.txt"
    fi
    for run in adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s$s adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s; do
        if [ -f "$A/logs/$run.log" ]; then
            { grep -E '^step +(50|20000) ' "$A/logs/$run.log" | grep -v rebuilt || true; } | cut -c1-240 \
                | sed "s/^/$run: /" >> "$O/finals.txt"
        fi
    done
done
PYTHONPATH=$SCORE_PATH python "$D/stage273/score273.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E '^(loaded|memorisation|anatomy|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O/finals.txt" "$O"/curves/*.json "$O"/logs/*.log; do
    if [ -f "$f" ] && grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/score.log" || { echo "stage 273 scoring did not finish"; exit 1; }
echo "$(date '+%F %T') stage 273 scoring DONE"
