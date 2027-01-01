#!/bin/bash
# Stage 370: five runs side by side on this PC's GPU, then the reading. The command is stage 302's arm Rn (test302.sh) with --place-weight 1. Run detached from the repo root:  setsid nohup bash .../run370.sh > .../run.log 2>&1 &
# A run is started once. TRAINED marks the end of training, SCORED of the reading. STEPS and TAG are for the smoke run only.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102 S=$D/causal/stage370 PY=/home/ng24/miniconda3/envs/monai_env/bin/python STEPS=${STEPS:-20000} TAG=${TAG:-s370_place1_cube_c8_20k}
say() { echo "$(date '+%F %T') $*"; }
echo $$ > $S/run.pid; echo 600 > /proc/self/oom_score_adj
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
[ "$STEPS" != 20000 ] || [ "$(sha256sum $S/rules370.md | cut -c1-12)" = "$(cat $S/rules.sha)" ] || { say "FAILED: other rules"; exit 1; }
while [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)" -gt 0 ]; do say "waiting: the GPU is in use"; sleep 120; done
say "training starts, trainer $(sha256sum $S/warm370.py | cut -c1-12), term $(sha256sum $S/places370.py | cut -c1-12)"; pids=()
for s in 6 7 8 9 10; do
    n=${TAG}_s$s; [ ! -e $D/runs/$n ] || { say "FAILED: $n exists"; exit 1; }
    PYTHONPATH=$S:$D:out/regional_pilot_20261028/shim:. $PY $S/warm370.py $D/bank_causal_nofield_fixedpos_s370_cube $D/runs/$n cold $STEPS 2000 --pool tail --t1key t1_04 --backbone ae --cut-residual \
        --code-batches 500 --code-neighbours 31 --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 8 --seed $s --keep-checkpoints --place-weight 1 > $D/logs/$n.log 2>&1 & pids+=($!)
done
wait "${pids[@]}"
for s in 6 7 8 9 10; do [ "$(tail -n 1 $D/logs/${TAG}_s$s.log)" = DONE ] || { say "FAILED: ${TAG}_s$s did not finish"; exit 1; }; done
say TRAINED | tee $S/TRAINED
[ "$STEPS" = 20000 ] || exit 0
mkdir -p $S/bundles $S/maps; P=$D/causal/stage267:$D:out/regional_pilot_20261028/shim:.; export CUDA_VISIBLE_DEVICES=
unset MALLOC_MMAP_MAX_ MALLOC_TRIM_THRESHOLD_
for s in 6 7 8 9 10; do
    n=${TAG}_s$s; old=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_cube_codebatch_predict0_c8_20k_s$s
    { PYTHONPATH=$P $PY $D/causal/stage302/bundle302.py $D/runs/$n $S/bundles/$n.npz && PYTHONPATH=$P $PY $D/causal/stage302/bundle302.py $D/runs/$n $S/bundles/$n.floor.npz --untrained \
        && PYTHONPATH=$P:$D/causal/stage277 $PY $S/score370.py bundle $D/runs/$n $S/maps/patch_s$s.npz && PYTHONPATH=$P:$D/causal/stage277 $PY $S/score370.py bundle $D/runs/$n $S/maps/untrained_s$s.npz --untrained \
        && PYTHONPATH=$P:$D/causal/stage277 $PY $S/score370.py bundle $D/runs/$old $S/maps/plain_s$s.npz; } || { say "FAILED: bundles of seed $s"; exit 1; }
done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$PY $S/score370.py read || { say "FAILED: the reading"; exit 1; }
say SCORED | tee $S/SCORED
