#!/bin/bash
# Stage 246 training (rules in causal/stage246/NOTES.md, written 17 Dec before any of its runs): one seed of arm B,
# stage 220's 2 mm 20-unit recipe exactly as CV ran it, trained for 50,000 steps on the bank's 1,121 training people
# plus the extra bank's rows (--extra-bank adni/stage246/extra/bank), a checkpoint kept every 2,000 steps. Then:
#   - the step-50,000 export (described, one way) and the step-20,000 export (the rules), both with export246.py (the
#     cluster's stage90/adni_width.py export, this stage's copy as warm, the gauge over all of B's training rows);
#   - the codes of the extra rows and of the bank's training rows by B at step 20,000 and by CV's model of the same
#     seed, each with its own exports' gauge (export246.py --extra-codes; the cohort readability, described).
# Gate E: the run's log must name the extra bank's row count and sha256 that the bank step's gates.json records
# (submit_s246.sh checks that pair against NOTES.md before submitting). Run inside Run:ai (a V100, not h1-h3):
#   bash out/burden_feasibility_20261102/stage246/job_train246.sh SEED
# The job always exits 0 (Run:ai retries a non-zero exit silently); its last line says DONE or FAILED. A pod Run:ai
# restarts after preemption finds a partial run without a DONE file: an unfinished training run is moved aside and
# trained again from step 0 (every run uninterrupted, as stages 220 and 233); a finished one keeps its training and
# redoes only the exports. Stage 233's job_train.sh, adapted.
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage246
SEED=${1:-}
finish() { echo "$(date '+%F %T') stage 246 train s$SEED $1"; exit 0; }
case " 42 1 2 " in *" $SEED "*) ;; *) finish "FAILED: unsupported seed '$SEED'" ;; esac
EXTRA=$O/extra/bank
MAIN_ROWS=1121
COMMON=(--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --content-units 20 --code-batches 500 --code-neighbours 31 --keep-checkpoints)
RUN=adni_n4_96_codebatch_predict1_c20_50k_j3_amigo_s$SEED
CV=adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s$SEED
LOG=$A/logs/$RUN.log
K=$A/runs/${RUN}_step20k
export PYTHONPATH=$D/stage246:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8 PYTHONWARNINGS=ignore
mkdir -p "$O/logs" "$O/exports" "$O/exports_20k" "$O/extra_codes" "$A/runs" "$A/logs" "$A/preempted" \
    || finish "FAILED: cannot make the output folders"
[ -e "$O/DONE_B_s$SEED" ] && finish "DONE (already done)"
echo "$(date '+%F %T') stage 246 train s$SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage246/warm.py | cut -c1-12)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
# CV ran on V100s (stage 220); B must too (submit_s246.sh excludes the A100s and h1-h3)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | head -n 1)
case "$GPU" in *V100*) ;; *) finish "FAILED: the GPU is '$GPU', not a V100" ;; esac
python -c "import warm, extra246, export246
for m in (warm, extra246, export246):
    assert m.__file__.endswith('/stage246/' + m.__name__ + '.py'), m.__file__
print('warm, extra246 and export246 from stage246')" || finish "FAILED: modules"
# Gate E's pair, from the bank step (its own check: no extra person in the bank's manifest)
read -r ROWS SHA < <(python -c "import json
e = json.load(open('$O/extra/gates.json'))['E']
assert e['pass'] and json.load(open('$O/extra/gates.json'))['P']['pass']
print(e['rows'], e['sha256'])") || finish "FAILED: $O/extra/gates.json lacks passing gates P and E"
TOTAL=$((MAIN_ROWS + ROWS))
EXTRA_LINE="extra bank: $ROWS rows from $EXTRA (sha256 $SHA); training set $MAIN_ROWS + $ROWS = $TOTAL rows, order seed 246"
trained() { grep -qE '^(TEST|DONE)' "$LOG" 2> /dev/null && [ -f "$A/runs/$RUN/model.pt" ] \
    && [ -f "$A/runs/$RUN/model_20000.pt" ] && [ -f "$A/runs/$RUN/report.json" ]; }
aside() {  # aside FILE...: moved into one folder under adni/preempted/
    local P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S) f
    mkdir -p "$P"
    for f in "$@"; do [ -e "$f" ] && mv "$f" "$P/"; done
    echo "$(date '+%F %T') moved to $P: $*"
}
OUTPUTS=("$O/exports/$RUN.npz" "$O/exports_20k/${RUN}_step20k.npz" "$K" "$O/extra_codes/${RUN}_step20k.npz"
    "$O/extra_codes/$CV.npz")
if trained; then
    echo "$(date '+%F %T') $RUN finished training before a restart: its exports are made again"
    aside "${OUTPUTS[@]}"
elif [ -e "$A/runs/$RUN" ] || [ -e "$LOG" ]; then
    echo "$(date '+%F %T') $RUN has a partial run (preempted): training again from step 0"
    aside "$A/runs/$RUN" "$LOG" "${OUTPUTS[@]}"
fi
if ! trained; then
    echo "$(date '+%F %T') stage246/warm.py $A/bank_n4_96 cold 50000 2000 ${COMMON[*]} --extra-bank $EXTRA --seed $SEED" \
        > "$LOG"
    python "$D/stage246/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 50000 2000 "${COMMON[@]}" --extra-bank "$EXTRA" \
        --seed "$SEED" >> "$LOG" 2>&1
    trained || finish "FAILED: $RUN did not finish training (see $LOG)"
fi
grep -qxF "$EXTRA_LINE" "$LOG" || finish "FAILED: $RUN's log does not name gate E's extra bank ($ROWS rows, ${SHA:0:12})"
GAUGE="gauge recomputed over all $TOTAL training rows ($MAIN_ROWS of the bank, $ROWS extra; the bank's split alone has $MAIN_ROWS)"
python "$D/stage246/export246.py" "$O/exports" "$A/runs/$RUN" > "$O/logs/export_B_s$SEED.log" 2>&1
[ -f "$O/exports/$RUN.npz" ] || finish "FAILED: no step-50,000 export (see $O/logs/export_B_s$SEED.log)"
grep -qxF "$GAUGE" "$O/logs/export_B_s$SEED.log" || finish "FAILED: the step-50,000 export did not use all training rows"
# Step 20,000 (the rules): a folder holding the run's report and that checkpoint, exported the same way
mkdir -p "$K" && cp "$A/runs/$RUN/report.json" "$K/report.json" && cp "$A/runs/$RUN/model_20000.pt" "$K/model.pt" \
    || finish "FAILED: cannot build $K"
python "$D/stage246/export246.py" "$O/exports_20k" "$K" > "$O/logs/export20k_B_s$SEED.log" 2>&1
[ -f "$O/exports_20k/${RUN}_step20k.npz" ] || finish "FAILED: no step-20,000 export (see $O/logs/export20k_B_s$SEED.log)"
grep -qxF "$GAUGE" "$O/logs/export20k_B_s$SEED.log" || finish "FAILED: the step-20,000 export did not use all training rows"
# The codes of the extra rows (cohort readability, described): B at step 20,000 and CV's model of the same seed
python "$D/stage246/export246.py" --extra-codes "$O/extra_codes/${RUN}_step20k.npz" "$K" "$EXTRA" \
    > "$O/logs/extra_codes_B_s$SEED.log" 2>&1
python "$D/stage246/export246.py" --extra-codes "$O/extra_codes/$CV.npz" "$A/runs/$CV" "$EXTRA" \
    > "$O/logs/extra_codes_CV_s$SEED.log" 2>&1
for f in "$O/extra_codes/${RUN}_step20k.npz" "$O/extra_codes/$CV.npz"; do
    [ -f "$f" ] || finish "FAILED: no $f (see $O/logs/extra_codes_*_s$SEED.log)"
done
grep -h '^EXTRA CODES' "$O/logs/extra_codes_B_s$SEED.log" "$O/logs/extra_codes_CV_s$SEED.log"
date '+%F %T' > "$O/DONE_B_s$SEED"
finish DONE
