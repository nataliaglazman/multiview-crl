#!/bin/bash
# Stage 290 (rules in causal/stage290/NOTES.md, written 21 Dec 12:37 before any export or code): one CPU job. Writes
# each stage 276 run's validation curve and stopping point (stage 267's rule), exports each stopped checkpoint with
# stage 276's export276.py from a folder holding the run's report and a link to that checkpoint as model.pt (stage
# 276's job), exports R1 seed 42 at 20,000 again (gate X), then runs score290.py score. Nothing is trained; stage 276's,
# 272's and 267's folders are only read. The three seeds of an arm export side by side (8 threads each). Run inside
# Run:ai:
#   bash out/burden_feasibility_20261102/stage290/job_s290.sh
# Writes adni/stage290/ (aggregates come back: score.json, stops.json, curves, logs); refuses if any holds a subject ID.
# Stage 272's job_s272.sh and stage 276's job_train.sh (its exports), adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage290
SCORE_SHA=b42814d389d1
[ "$(sha256sum $D/stage290/score290.py | cut -c1-12)" = "$SCORE_SHA" ] \
    || { echo "REFUSED: stage290/score290.py is not the checked $SCORE_SHA"; exit 2; }
[ "$(sha256sum $D/stage276/warm.py | cut -c1-12)" = 7722db0a2a5e ] \
    || { echo "REFUSED: stage276/warm.py is not stage 276's checked copy 7722db0a2a5e"; exit 2; }
[ "$(sha256sum $D/stage276/export276.py | cut -c1-12)" = 1e1537ea7743 ] \
    || { echo "REFUSED: stage276/export276.py is not 1e1537ea7743"; exit 2; }
[ "$(sha256sum $D/stage90/adni_width.py | cut -c1-12)" = 04369a9e05ec ] \
    || { echo "REFUSED: stage90/adni_width.py is not 04369a9e05ec"; exit 2; }
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
mkdir -p "$O/logs" "$O/ckpt" "$O/exports" "$O/exports_x" "$O/curves"
echo "$(date '+%F %T') stage 290 on $(hostname); score290.py $SCORE_SHA"
# The measures: stage 260 S's seeds260.py with stage 222's memorisation.py and seed_stability.py; stage 251's
# score251.py with stage 187's readout. This stage's folder comes after the root, as in stages 272 and 276.
SCORE_PATH=$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage90:$D:$D/stage290:out/regional_pilot_20261028/shim:.
PYTHONPATH=$SCORE_PATH python -c "import score290, seeds260, memorisation, seed_stability, score251
import retrain, width, adni_anchors, own_parts, shared_measures, code_to_code
assert score290.__file__.endswith('/stage290/score290.py'), score290.__file__
assert seeds260.__file__.endswith('/stage260/seeds260.py'), seeds260.__file__
for m in (memorisation, seed_stability):
    assert m.__file__.endswith('/stage222/' + m.__name__ + '.py'), m.__file__
assert score251.__file__.endswith('/stage251/score251.py'), score251.__file__
for m in (retrain, width, adni_anchors, own_parts, shared_measures, code_to_code):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
print('score290 from stage290; seeds260 from stage260; memorisation and seed_stability from stage222; score251 from '
      'stage251; the readout from stage187')"
# 1. The validation curves (aggregates) and the stopping points; gate S's checks.
OMP_NUM_THREADS=1 PYTHONPATH=$SCORE_PATH python "$D/stage290/score290.py" curves "$A" "$O"
# 2. The exports. An export is good if it loads and records the expected step; a bad one (a restart cut its writing)
# is removed and made again. export228 reuses a good export newer than its checkpoint.
EXPORT_PATH=$D/stage276:$D/stage90:$D:out/regional_pilot_20261028/shim:.
PYTHONPATH=$EXPORT_PATH python -c "import warm; assert warm.__file__.endswith('/stage276/warm.py'), warm.__file__
print('export imports', warm.__file__, 'device', warm.pick_device())"
good_export() { # FILE STEP
    [ -f "$1" ] && [ "$(PYTHONPATH= python -c "import json, sys, numpy as np
print(json.loads(str(np.load(sys.argv[1])['meta']))['step'])" "$1" 2> /dev/null)" = "$2" ]
}
export_one() { # RUN STEP OUT_DIR LOG
    local run=$1 step=$2 dir=$3 log=$4
    local k=$(( step / 1000 ))
    local ckpt=$PWD/$A/runs/$run/model_$(printf %05d "$step").pt
    test -f "$ckpt" || { echo "missing checkpoint: $ckpt"; return 1; }
    local f=$O/ckpt/${run}_step${k}k
    local out=$dir/${run}_step${k}k.npz
    mkdir -p "$f"
    cp "$A/runs/$run/report.json" "$f/report.json"
    ln -sfn "$ckpt" "$f/model.pt"
    if [ -e "$out" ] && ! good_export "$out" "$step"; then
        echo "$(date '+%F %T') $out is unreadable or records another step: made again"
        rm -f "$out"
    fi
    local t0
    t0=$(date +%s)
    OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8 PYTHONPATH=$EXPORT_PATH \
        python "$D/stage276/export276.py" "$dir" "$f" >> "$log" 2>&1 || { echo "export of ${run}_step${k}k failed"; return 1; }
    good_export "$out" "$step" || { echo "missing export: $out (or it records another step than $step)"; return 1; }
    echo "$(date '+%F %T') exported ${run}_step${k}k into ${dir##*/} ($(( $(date +%s) - t0 )) s)"
}
declare -A BASE=([A2]=adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo
    [R1]=adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly
    [A1]=adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo)
failed=0
for ARM in A2 R1 A1; do
    pids=()
    for SEED in 42 1 2; do
        step=$(PYTHONPATH=$SCORE_PATH python "$D/stage290/score290.py" stop "$O" "$ARM" "$SEED")
        echo "$(date '+%F %T') $ARM seed $SEED: stopping point $step"
        export_one "${BASE[$ARM]}_s$SEED" "$step" "$O/exports" "$O/logs/export_${ARM}_s$SEED.log" &
        pids+=($!)
    done
    if [ "$ARM" = R1 ]; then  # gate X beside R1's three
        export_one "${BASE[R1]}_s42" 20000 "$O/exports_x" "$O/logs/export_x.log" &
        pids+=($!)
    fi
    for p in "${pids[@]}"; do wait "$p" || failed=1; done
done
[ "$failed" = 0 ] || { echo "an export failed"; exit 1; }
# 3. The scores.
echo "$(date '+%F %T') scoring"
OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24 THREADS=24 PYTHONPATH=$SCORE_PATH \
    python "$D/stage290/score290.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E '^(exports|gate X|2mm|1mm|memorisation|anatomy|SCORE)' "$O/logs/score.log" | cut -c1-300 || true
for f in "$O/score.json" "$O/stops.json" "$O"/curves/*.json "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/score.log" || { echo "stage 290 scoring did not finish"; exit 1; }
echo "$(date '+%F %T') stage 290 DONE"
