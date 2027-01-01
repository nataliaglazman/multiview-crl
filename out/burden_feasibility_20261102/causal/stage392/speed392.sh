#!/bin/bash
# Stage 392: what --imix costs a step, on the PC's card, one region alone, on mock392.sh's made-up leftovers.   bash speed392.sh WORK gPP
cd "$1/checkout" || exit 1; G=$2 D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage392 T=$1/speed; rm -rf "${T:?}"; mkdir -p "$T"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
for x in ${3---imix ""}; do
    PYTHONPATH=$H/trainer:$D/stage301:$D/stage90:$D:out/regional_pilot_20261028/shim:. /home/ng24/miniconda3/envs/monai_env/bin/python $H/peel392.py train F16 $G $A/stage392/boxes $A/bank_n4_96 $A/bank_n4_192 "$T/x_F16_${G}_x$x" cold 450 450 --pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 32 --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 1 $x 2>&1 | while IFS= read -r l; do echo "$(date +%s.%N) $l"; done > "$T/log$x"
    echo "${x:-recipe}: $(awk '$2 == "step" && $3 == 100 {a = $1} $2 == "step" && $3 == 400 {b = $1} END {print (b - a) / 300}' "$T/log$x") s a step (steps 100 to 400)"
done
