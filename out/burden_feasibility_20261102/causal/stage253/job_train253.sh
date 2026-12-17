#!/bin/bash
# Stage 253 training (rules in causal/stage253/NOTES.md, written 17 Dec before any of its runs): one seed of arm G,
# stage 220's 2 mm 20-unit recipe exactly as CV ran it, with every code-batch rebuild coded in the recomputed gauge
# (--rebuild-gauge recomputed), a checkpoint kept every 2,000 steps. Then the step-20,000 export with export253.py (the
# cluster's stage90/adni_width.py export, this stage's copy as warm, the gauge over all 1,121 training subjects, as for
# CV). Gate R: the log must hold the 40 rebuild-gauge lines (steps 1, 501, ..., 19,501), each over the 1,121 subjects.
# Run inside Run:ai (a V100, not the A100s or h1-h3):
#   bash out/burden_feasibility_20261102/stage253/job_train253.sh SEED
# The job always exits 0 (Run:ai retries a non-zero exit silently); its last line says DONE or FAILED. A pod Run:ai
# restarts after preemption finds a partial run without a DONE file: an unfinished training run is moved aside and
# trained again from step 0 (every run uninterrupted, as stages 220, 233 and 246); a finished one keeps its training
# and redoes only the export. Stage 246's job_train246.sh, adapted.
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage253
SEED=${1:-}
finish() { echo "$(date '+%F %T') stage 253 train s$SEED $1"; exit 0; }
case " 42 1 2 " in *" $SEED "*) ;; *) finish "FAILED: unsupported seed '$SEED'" ;; esac
MAIN_ROWS=1121
COMMON=(--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --content-units 20 --code-batches 500 --code-neighbours 31 --keep-checkpoints)
RUN=adni_n4_96_codebatch_predict1_c20_20k_j3_regauge_s$SEED
LOG=$A/logs/$RUN.log
export PYTHONPATH=$D/stage253:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8 PYTHONWARNINGS=ignore
mkdir -p "$O/logs" "$O/exports" "$A/runs" "$A/logs" "$A/preempted" || finish "FAILED: cannot make the output folders"
[ -e "$O/DONE_G_s$SEED" ] && finish "DONE (already done)"
echo "$(date '+%F %T') stage 253 train s$SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage253/warm.py | cut -c1-12)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
# CV ran on V100s (stage 220); G must too (submit_s253.sh excludes the A100s and h1-h3)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | head -n 1)
case "$GPU" in *V100*) ;; *) finish "FAILED: the GPU is '$GPU', not a V100" ;; esac
python -c "import warm, export253
for m in (warm, export253):
    assert m.__file__.endswith('/stage253/' + m.__name__ + '.py'), m.__file__
print('warm and export253 from stage253')" || finish "FAILED: modules"
trained() { grep -qE '^(TEST|DONE)' "$LOG" 2> /dev/null && [ -f "$A/runs/$RUN/model.pt" ] \
    && [ -f "$A/runs/$RUN/model_20000.pt" ] && [ -f "$A/runs/$RUN/report.json" ]; }
aside() {  # aside FILE...: moved into one folder under adni/preempted/
    local P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S) f
    mkdir -p "$P"
    for f in "$@"; do [ -e "$f" ] && mv "$f" "$P/"; done
    echo "$(date '+%F %T') moved to $P: $*"
}
if trained; then
    echo "$(date '+%F %T') $RUN finished training before a restart: its export is made again"
    aside "$O/exports/$RUN.npz"
elif [ -e "$A/runs/$RUN" ] || [ -e "$LOG" ]; then
    echo "$(date '+%F %T') $RUN has a partial run (preempted): training again from step 0"
    aside "$A/runs/$RUN" "$LOG" "$O/exports/$RUN.npz"
fi
if ! trained; then
    echo "$(date '+%F %T') stage253/warm.py $A/bank_n4_96 cold 20000 2000 ${COMMON[*]} --rebuild-gauge recomputed --seed $SEED" \
        > "$LOG"
    python "$D/stage253/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 2000 "${COMMON[@]}" --rebuild-gauge recomputed \
        --seed "$SEED" >> "$LOG" 2>&1
    trained || finish "FAILED: $RUN did not finish training (see $LOG)"
fi
# Gate R's lines: one per rebuild, each over the bank's 1,121 training subjects
n=$(grep -cE "^step +[0-9]+ rebuild gauge recomputed over $MAIN_ROWS training subjects; " "$LOG")
[ "$n" = 40 ] || finish "FAILED: $RUN's log has $n rebuild-gauge lines over $MAIN_ROWS subjects, not 40"
python "$D/stage253/export253.py" "$O/exports" "$A/runs/$RUN" > "$O/logs/export_G_s$SEED.log" 2>&1
[ -f "$O/exports/$RUN.npz" ] || finish "FAILED: no export (see $O/logs/export_G_s$SEED.log)"
python -c "import numpy as np
d = np.load('$O/exports/$RUN.npz')
assert d['code_train'].shape == (2, $MAIN_ROWS, 20), d['code_train'].shape
assert 'gauge_recomputed_mean' in d.files and np.isfinite(d['code_train']).all()
print('export: codes for', d['code_train'].shape[1], 'training subjects; gauge recomputed')" \
    || finish "FAILED: the export is not a 20-unit export of the $MAIN_ROWS training subjects with a recomputed gauge"
date '+%F %T' > "$O/DONE_G_s$SEED"
finish DONE
