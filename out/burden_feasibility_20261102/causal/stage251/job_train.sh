#!/bin/bash
# Stage 251 training (rules in causal/stage251/NOTES.md, written 17 Dec before any of its runs or code): one arm and seed
# of stage 131's 2 mm recipe at 512 units with the autoencoder's encoder, trained by the InfoNCE (E512) or by
# reconstruction alone (P512). Trains with stage 228's copy (stage228/warm.py 9a37181e57fe) and exports with stage 228's
# export228.py (e39d2e2c8bc3), both unchanged and run from the checkout's stage228/. Exports step 20,000 and step 10,000,
# and for P512 the kept checkpoint with the lowest held-out reconstruction (described); E512's job also exports the
# seed's untrained twin (E512 and P512 start from the same weights). Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage251/job_train.sh ARM SEED     (ARM E or P)
# Stage 228's job_train.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage251
ARM=${1:?usage: job_train.sh ARM SEED}
SEED=${2:?usage: job_train.sh ARM SEED}
case " 42 1 2 " in *" $SEED "*) ;; *) echo "REFUSED: unsupported seed: $SEED"; exit 2 ;; esac
case "$ARM" in
    E) EXTRA=(); TAG=aeenc ;;
    P) EXTRA=(--recon-only); TAG=aerecon ;;
    *) echo "REFUSED: unsupported arm: $ARM"; exit 2 ;;
esac
[ "$(sha256sum $D/stage228/warm.py | cut -c1-12)" = 9a37181e57fe ] \
    || { echo "REFUSED: stage228/warm.py is not stage 228's copy 9a37181e57fe"; exit 2; }
[ "$(sha256sum $D/stage228/export228.py | cut -c1-12)" = e39d2e2c8bc3 ] \
    || { echo "REFUSED: stage228/export228.py is not e39d2e2c8bc3"; exit 2; }
# Stage 131's recipe with --predict-weight 0, at 512 units, on the autoencoder's encoder (NOTES.md).
COMMON=(--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 512 --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae)
RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_${TAG}_s$SEED
export PYTHONPATH=$D/stage228:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/exports" "$O/exports_10k" "$O/exports_best" "$O/exports_untrained" "$A/runs" "$A/logs"
if [ -e "$O/DONE_${ARM}_s$SEED" ]; then echo "$RUN is already done"; exit 0; fi
# A run Run:ai restarts after preemption has a partial folder and no DONE file: move it aside and train again from
# step 0 (no resume, so every run is uninterrupted), as stage 228's job does.
if [ -e "$A/runs/$RUN" ] || [ -e "$O/exports/$RUN.npz" ]; then
    P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S)
    mkdir -p "$P"
    for f in "$A/runs/$RUN" "$A/runs/${RUN}_step10k" "$A/runs/${RUN}_best" "$A/runs/${RUN}_untrained" "$A/logs/$RUN.log" \
        "$O/exports/$RUN.npz" "$O/exports_10k/${RUN}_step10k.npz" "$O/exports_best/${RUN}_best.npz" \
        "$O/exports_untrained/${RUN}_untrained.npz"; do [ -e "$f" ] && mv "$f" "$P/"; done
    echo "$(date '+%F %T') $RUN had a partial run (preempted): moved to $P; training again from step 0"
fi
echo "$(date '+%F %T') arm $ARM seed $SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage228/warm.py | cut -c1-12)"
echo "gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)"
echo "$(date '+%F %T') stage228/warm.py $A/bank_n4_96 cold 20000 2000 ${COMMON[*]} ${EXTRA[*]} --seed $SEED" \
    > "$A/logs/$RUN.log"
python "$D/stage228/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 2000 "${COMMON[@]}" "${EXTRA[@]}" --seed "$SEED" \
    >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
python -c "import warm; assert warm.__file__.endswith('/stage228/warm.py'), warm.__file__; print('export imports', warm.__file__)"
python "$D/stage228/export228.py" "$O/exports" "$A/runs/$RUN" > "$O/logs/export_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports/$RUN.npz" || { echo "missing export: $O/exports/$RUN.npz"; exit 1; }
# Described: the step-10,000 checkpoint, exported the same way from a folder holding its report and that checkpoint.
K=$A/runs/${RUN}_step10k
mkdir -p "$K"
cp "$A/runs/$RUN/report.json" "$K/report.json"
cp "$A/runs/$RUN/model_10000.pt" "$K/model.pt"
python "$D/stage228/export228.py" "$O/exports_10k" "$K" > "$O/logs/export10k_${ARM}_s$SEED.log" 2>&1
test -f "$O/exports_10k/${RUN}_step10k.npz" || { echo "missing export: $O/exports_10k/${RUN}_step10k.npz"; exit 1; }
if [ "$ARM" = P ]; then
    # Described: the kept checkpoint (steps 2,000-20,000) with the lowest held-out reconstruction, as stage 228 exports it.
    BEST=$(python - "$A/runs/$RUN/report.json" <<'EOF'
import json, sys
rows = [r for r in json.load(open(sys.argv[1]))["history"] if r["step"] >= 2000 and "heldout_recon" in r]
print(min(rows, key=lambda r: r["heldout_recon"])["step"])
EOF
)
    B=$A/runs/${RUN}_best
    mkdir -p "$B"
    cp "$A/runs/$RUN/report.json" "$B/report.json"
    if [ "$BEST" = 20000 ]; then cp "$A/runs/$RUN/model.pt" "$B/model.pt"; else cp "$A/runs/$RUN/model_$(printf %05d "$BEST").pt" "$B/model.pt"; fi
    echo "best held-out reconstruction at step $BEST" > "$O/logs/best_${ARM}_s$SEED.txt"
    python "$D/stage228/export228.py" "$O/exports_best" "$B" > "$O/logs/exportbest_${ARM}_s$SEED.log" 2>&1
    test -f "$O/exports_best/${RUN}_best.npz" || { echo "missing export: $O/exports_best/${RUN}_best.npz"; exit 1; }
else
    # Described: the seed's untrained twin (warm.load_ae_run at the run's seed, shared by E512 and P512), exported once.
    U=$A/runs/${RUN}_untrained
    mkdir -p "$U"
    cp "$A/runs/$RUN/report.json" "$U/report.json"
    rm -f "$O/exports_untrained/${RUN}_untrained.npz"
    python "$D/stage251/export_twin251.py" "$O/exports_untrained" "$U" > "$O/logs/exportuntrained_s$SEED.log" 2>&1
    test -f "$O/exports_untrained/${RUN}_untrained.npz" || { echo "missing export: ${RUN}_untrained.npz"; exit 1; }
fi
echo DONE > "$O/DONE_${ARM}_s$SEED"
echo "$(date '+%F %T') arm $ARM seed $SEED DONE"
