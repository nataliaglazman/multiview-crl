#!/bin/bash
# Stages 205 and 206 training (rules in causal/stage205/NOTES.md and causal/stage206/NOTES.md, written 14 Dec before
# any of their runs): one arm and seed of stage 131's 2 mm 20-unit recipe with one change, then its export. Run inside
# Run:ai:
#   bash out/burden_feasibility_20261102/stage205/job_train.sh ARM SEED     (ARM N, W or D: stage 205; R: stage 206)
# Trains with stage205/warm.py (one copy serves both stages; submit_s205.sh checks it) and keeps a checkpoint every 2,000
# steps. The export is stage205/export205.py: stage90/adni_width.py's export with the copy imported as warm, and for N
# the scaled backbone rebuilt from the run's report.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
ARM=${1:?usage: job_train.sh ARM SEED}
SEED=${2:?usage: job_train.sh ARM SEED}
case " 42 1 2 " in *" $SEED "*) ;; *) echo "unsupported seed: $SEED"; exit 2 ;; esac
case "$ARM" in
    N) EXTRA=(--backbone-scale 0.5); TAG=bscale05; O=$A/stage205 ;;
    W) EXTRA=(--weight-decay 0.1); TAG=wd01; O=$A/stage205 ;;
    D) EXTRA=(--head-dropout 0.2); TAG=hdrop02; O=$A/stage205 ;;
    R) EXTRA=(--recon-weight auto); TAG=recon; O=$A/stage206 ;;
    *) echo "unsupported arm: $ARM"; exit 2 ;;
esac
COMMON=(--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --content-units 20 --code-batches 500 --code-neighbours 31 --keep-checkpoints)
RUN=adni_n4_96_codebatch_predict1_c20_20k_j3_${TAG}_s$SEED
export PYTHONPATH=$D/stage205:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/exports" "$A/runs" "$A/logs"
if [ -e "$O/DONE_${ARM}_s$SEED" ]; then echo "$RUN is already done"; exit 0; fi
# Added 14 Dec 17:50 (user's OK) after four runs were preempted at 14:29: a run Run:ai restarts after preemption has a
# partial folder and no DONE file; move it aside and train again from step 0 (no resume, so every run is uninterrupted).
if [ -e "$A/runs/$RUN" ] || [ -e "$O/exports/$RUN.npz" ]; then
    P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S)
    mkdir -p "$P"
    for f in "$A/runs/$RUN" "$A/logs/$RUN.log" "$O/exports/$RUN.npz"; do [ -e "$f" ] && mv "$f" "$P/"; done
    echo "$(date '+%F %T') $RUN had a partial run (preempted): moved to $P; training again from step 0"
fi
echo "$(date '+%F %T') arm $ARM seed $SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage205/warm.py | cut -c1-12)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "$(date '+%F %T') stage205/warm.py $A/bank_n4_96 cold 20000 2000 ${COMMON[*]} ${EXTRA[*]} --seed $SEED" \
    > "$A/logs/$RUN.log"
python "$D/stage205/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 2000 "${COMMON[@]}" "${EXTRA[@]}" --seed "$SEED" \
    >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
python -c "import warm; assert warm.__file__.endswith('/stage205/warm.py'), warm.__file__; print('export imports', warm.__file__)"
python "$D/stage205/export205.py" "$O/exports" "$A/runs/$RUN" > "$O/logs/export_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports/$RUN.npz" || { echo "missing export: $O/exports/$RUN.npz"; exit 1; }
echo DONE > "$O/DONE_${ARM}_s$SEED"
echo "$(date '+%F %T') arm $ARM seed $SEED DONE"
