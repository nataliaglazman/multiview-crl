#!/bin/bash
# Stage 272 (rules in causal/stage272/NOTES.md, written 19 Dec before any of its exports or code): one CPU job. For each
# seed of stage 267's arm R (E512 on the scan alone), writes the validation curve from the run's report.json and exports
# all ten checkpoints (2,000 to 20,000 steps) with stage 228's export228.py, unchanged, each from a folder holding the
# run's report and a link to that checkpoint as model.pt, as stage 267's job did; checks each export records its
# checkpoint's step. Then score272.py score reads E512 (stage 251), R's checkpoints, R_stop and ae512 (stage 175, gate
# A). Nothing is trained; stage 267's folders are only read. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage272/job_s272.sh
# Writes adni/stage272/ (aggregates come back: score.json, finals.txt, curves, logs); refuses if any of those holds a
# subject ID. Stage 267's job_train.sh (its checkpoint exports) and job_s267_score.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage272
SCORE_SHA=acdae232158c
[ "$(sha256sum $D/stage272/score272.py | cut -c1-12)" = "$SCORE_SHA" ] \
    || { echo "REFUSED: stage272/score272.py is not the checked $SCORE_SHA"; exit 2; }
[ "$(sha256sum $D/stage228/warm.py | cut -c1-12)" = 9a37181e57fe ] \
    || { echo "REFUSED: stage228/warm.py is not stage 228's copy 9a37181e57fe"; exit 2; }
[ "$(sha256sum $D/stage228/export228.py | cut -c1-12)" = e39d2e2c8bc3 ] \
    || { echo "REFUSED: stage228/export228.py is not e39d2e2c8bc3"; exit 2; }
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs" "$O/ckpt" "$O/exports_ckpt" "$O/curves"
echo "$(date '+%F %T') stage 272 on $(hostname); score272.py $SCORE_SHA"
# An export is good if it loads and records the expected step; a bad one (a restart cut its writing) is removed and
# made again. export228 reuses a good export newer than its checkpoint.
good_export() { # FILE STEP
    [ -f "$1" ] && [ "$(PYTHONPATH= python -c "import json, sys, numpy as np
print(json.loads(str(np.load(sys.argv[1])['meta']))['step'])" "$1" 2> /dev/null)" = "$2" ]
}
EXPORT_PATH=$D/stage228:$D/stage90:$D:out/regional_pilot_20261028/shim:.
PYTHONPATH=$EXPORT_PATH python -c "import warm; assert warm.__file__.endswith('/stage228/warm.py'), warm.__file__
print('export imports', warm.__file__, 'device', warm.pick_device())"
for SEED in 42 1 2; do
    RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s$SEED
    test -f "$A/runs/$RUN/report.json" || { echo "missing: $A/runs/$RUN/report.json"; exit 1; }
    # The validation curve (aggregates): every evaluation's held-out loss on the 275 validation people.
    python - "$A/runs/$RUN/report.json" "$O/curves/R_s$SEED.json" <<'EOF'
import json, sys
history = json.load(open(sys.argv[1]))["history"]
curve = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "top1": r["heldout"]["top1"]["mean"],
          "train_top1": r["heldout"]["train_top1"]["mean"], "subjects": r["heldout"]["subjects"]} for r in history]
json.dump({"run": sys.argv[1].split("/")[-2], "curve": curve}, open(sys.argv[2], "w"), indent=1)
print("curve", sys.argv[1].split("/")[-2], len(curve), "evaluations, lowest held-out loss at step",
      min((r["heldout_loss"], r["step"]) for r in curve if r["step"] > 0)[1])
EOF
    for step in $(seq 2000 2000 20000); do
        k=$(( step / 1000 ))
        ckpt=$PWD/$A/runs/$RUN/model_$(printf %05d "$step").pt
        test -f "$ckpt" || { echo "missing checkpoint: $ckpt"; exit 1; }
        f=$O/ckpt/${RUN}_step${k}k
        out=$O/exports_ckpt/${RUN}_step${k}k.npz
        mkdir -p "$f"
        cp "$A/runs/$RUN/report.json" "$f/report.json"
        ln -sfn "$ckpt" "$f/model.pt"
        if [ -e "$out" ] && ! good_export "$out" "$step"; then
            echo "$(date '+%F %T') $out is unreadable or records another step: made again"
            rm -f "$out"
        fi
        t0=$(date +%s)
        PYTHONPATH=$EXPORT_PATH python "$D/stage228/export228.py" "$O/exports_ckpt" "$f" >> "$O/logs/export_R_s$SEED.log" 2>&1
        good_export "$out" "$step" || { echo "missing export: $out (or it records another step than $step)"; exit 1; }
        echo "$(date '+%F %T') exported ${RUN}_step${k}k ($(( $(date +%s) - t0 )) s)"
    done
done
# The log lines (gate P, described): each R run's GPU, its arm line, step 0, 50 and every 1,000 steps (each evaluation's
# held-out loss).
: > "$O/finals.txt"
for s in 42 1 2; do
    run=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s$s
    if [ -f "$A/logs/stage267_R_s$s.log" ]; then
        { grep -E '^gpu ' "$A/logs/stage267_R_s$s.log" | tail -n 1 || true; } | cut -c1-120 \
            | sed "s/^/$run: /" >> "$O/finals.txt"
    fi
    test -f "$A/logs/$run.log" || { echo "missing: $A/logs/$run.log"; exit 1; }
    { grep -E '^step +(0|50|[0-9]*000) ' "$A/logs/$run.log" | grep -v rebuilt || true; } | cut -c1-240 \
        | sed "s/^/$run: /" >> "$O/finals.txt"
    { grep -E '^input: the scan alone' "$A/logs/$run.log" || true; } | cut -c1-240 | sed "s/^/$run: /" >> "$O/finals.txt"
done
# The measures: stage 260 S's seeds260.py with stage 222's memorisation.py and seed_stability.py; stage 251's
# score251.py with stage 187's readout. This stage's folder comes after the root so that every other import resolves as
# in stages 251, 260, 266 and 267.
SCORE_PATH=$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage90:$D:$D/stage272:out/regional_pilot_20261028/shim:.
PYTHONPATH=$SCORE_PATH python -c "import score272, seeds260, memorisation, seed_stability, score251
import retrain, width, adni_anchors, own_parts, shared_measures, code_to_code
assert score272.__file__.endswith('/stage272/score272.py'), score272.__file__
assert seeds260.__file__.endswith('/stage260/seeds260.py'), seeds260.__file__
for m in (memorisation, seed_stability):
    assert m.__file__.endswith('/stage222/' + m.__name__ + '.py'), m.__file__
assert score251.__file__.endswith('/stage251/score251.py'), score251.__file__
for m in (retrain, width, adni_anchors, own_parts, shared_measures, code_to_code):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
print('score272 from stage272; seeds260 from stage260; memorisation and seed_stability from stage222; score251 from '
      'stage251; the readout from stage187')"
echo "$(date '+%F %T') scoring"
PYTHONPATH=$SCORE_PATH python "$D/stage272/score272.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E '^(curves|loaded|export steps|memorisation|anatomy|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O/finals.txt" "$O"/curves/*.json "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/score.log" || { echo "stage 272 scoring did not finish"; exit 1; }
echo "$(date '+%F %T') stage 272 DONE"
