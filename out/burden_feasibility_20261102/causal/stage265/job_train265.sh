#!/bin/bash
# Stage 265 training (rules in causal/stage265/NOTES.md, written 18 Dec before any of its runs or code): one arm and
# seed of E512's job (stage 251: InfoNCE on the autoencoder's encoder at 512 units, on C's pipeline) with one or two of
# the recipe's pieces put back: T (TailCode beside E's linear map, BatchNorm gauge), Tr (T with the running gauge), P
# (the prediction term, its target the GAP of E's map), TP (T and P). Trains with this stage's trainer copy
# (stage265/warm.py) and exports with export265.py, both checked by checksum. Exports step 20,000 and step 10,000, and
# for a tail arm writes its TailCode share (tailshare265.py, described). The
# arms start from E512's untrained network, whose codes stage 251 already exported (exports_untrained), so no twin here.
# Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage265/job_train265.sh ARM SEED     (ARM T, Tr, P or TP)
# Stage 251's job_train.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage265
ARM=${1:?usage: job_train265.sh ARM SEED}
SEED=${2:?usage: job_train265.sh ARM SEED}
WARM_SHA=04525d00c7fe
EXPORT_SHA=486e9dd29366
case " 42 1 2 " in *" $SEED "*) ;; *) echo "REFUSED: unsupported seed: $SEED"; exit 2 ;; esac
case "$ARM" in
    E) EXTRA=(--predict-weight 0); RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$SEED ;;
    T) EXTRA=(--predict-weight 0 --ae-tails); RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_tail_s$SEED ;;
    Tr) EXTRA=(--predict-weight 0 --ae-tails --gauge running); RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_tailrun_s$SEED ;;
    P) EXTRA=(--predict-weight 1); RUN=adni_n4_96_codebatch_predict1_c512_20k_j3_aeenc_s$SEED ;;
    TP) EXTRA=(--predict-weight 1 --ae-tails); RUN=adni_n4_96_codebatch_predict1_c512_20k_j3_aeenc_tail_s$SEED ;;
    *) echo "REFUSED: unsupported arm: $ARM"; exit 2 ;;
esac
# Arm E is stage 251's E512 (reused, never trained here); its line exists only so the copy check reads its flags.
[ "$ARM" != E ] || { echo "REFUSED: arm E is stage 251's E512, not retrained"; exit 2; }
[ "$(sha256sum $D/stage265/warm.py | cut -c1-12)" = "$WARM_SHA" ] \
    || { echo "REFUSED: stage265/warm.py is not $WARM_SHA"; exit 2; }
[ "$(sha256sum $D/stage265/export265.py | cut -c1-12)" = "$EXPORT_SHA" ] \
    || { echo "REFUSED: stage265/export265.py is not $EXPORT_SHA"; exit 2; }
# E512's flags (stage 251's job_train.sh COMMON) without --predict-weight, which each arm sets (NOTES.md).
COMMON=(--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --content-units 512 --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae)
export PYTHONPATH=$D/stage265:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 THREADS=4
mkdir -p "$O/logs" "$O/exports" "$O/exports_10k" "$O/tailshare" "$A/runs" "$A/logs"
if [ -e "$O/DONE_${ARM}_s$SEED" ]; then echo "$RUN is already done"; exit 0; fi
# A run Run:ai restarts after preemption has a partial folder and no DONE file: move it aside and train again from
# step 0 (no resume, so every run is uninterrupted), as stage 251's job does.
if [ -e "$A/runs/$RUN" ] || [ -e "$O/exports/$RUN.npz" ]; then
    P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S)
    mkdir -p "$P"
    for f in "$A/runs/$RUN" "$A/runs/${RUN}_step10k" "$A/logs/$RUN.log" "$O/exports/$RUN.npz" \
        "$O/exports_10k/${RUN}_step10k.npz"; do [ -e "$f" ] && mv "$f" "$P/"; done
    echo "$(date '+%F %T') $RUN had a partial run (preempted): moved to $P; training again from step 0"
fi
echo "$(date '+%F %T') arm $ARM seed $SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage265/warm.py | cut -c1-12)"
echo "gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)"
echo "$(date '+%F %T') stage265/warm.py $A/bank_n4_96 cold 20000 2000 ${COMMON[*]} ${EXTRA[*]} --seed $SEED" \
    > "$A/logs/$RUN.log"
python "$D/stage265/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 2000 "${COMMON[@]}" "${EXTRA[@]}" --seed "$SEED" \
    >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
python -c "import warm; assert warm.__file__.endswith('/stage265/warm.py'), warm.__file__; print('export imports', warm.__file__)"
python "$D/stage265/export265.py" "$O/exports" "$A/runs/$RUN" > "$O/logs/export_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports/$RUN.npz" || { echo "missing export: $O/exports/$RUN.npz"; exit 1; }
# Described: the step-10,000 checkpoint, exported the same way from a folder holding its report and that checkpoint.
K=$A/runs/${RUN}_step10k
mkdir -p "$K"
cp "$A/runs/$RUN/report.json" "$K/report.json"
cp "$A/runs/$RUN/model_10000.pt" "$K/model.pt"
python "$D/stage265/export265.py" "$O/exports_10k" "$K" > "$O/logs/export10k_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports_10k/${RUN}_step10k.npz" || { echo "missing export: $O/exports_10k/${RUN}_step10k.npz"; exit 1; }
echo DONE > "$O/DONE_${ARM}_s$SEED"
# Described only, after DONE so it cannot hold a run back: a tail arm's TailCode share of its code's variance on the
# new subjects (tailshare265.py; aggregates).
case "$ARM" in
    T|Tr|TP) python "$D/stage265/tailshare265.py" "$O/tailshare/tailshare_$RUN.json" "$A/runs/$RUN" "$A/bank_n4_96"         > "$O/logs/tailshare_${ARM}_s$SEED.log" 2>&1 || echo "tail share failed (described only)" ;;
esac
echo "$(date '+%F %T') arm $ARM seed $SEED DONE"
