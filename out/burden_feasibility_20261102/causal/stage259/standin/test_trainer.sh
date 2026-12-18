#!/bin/bash
# Scratch test of stage 259's trainer copy on the PC (stand-in tree; the main bank's 2,000 subjects stand in).
set -uo pipefail
X=$(dirname "$0")/tree; cd "$X"
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH
T=out/burden_feasibility_20261102
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100
FLAGS="--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3 --patch-weight 0"
FLAGS="$FLAGS --content-units 8 --contrastive-loss-type infonce --predict-weight 1"
B=$T/bank_standin
echo "$(date +%T) T1: cold runs, tracked twice, the copy, the copy with --carry-state"
THREADS=3 bash $T/runai_warm.sh t1_tracked_a $B 20 10 $FLAGS --seed 6 &
THREADS=3 bash $T/runai_warm.sh t1_tracked_b $B 20 10 $FLAGS --seed 6 &
WARM=stage259/warm.py THREADS=3 bash $T/runai_warm.sh t1_copy $B 20 10 $FLAGS --seed 6 &
WARM=stage259/warm.py THREADS=3 bash $T/runai_warm.sh t1_copy_carry $B 20 10 $FLAGS --seed 6 --carry-state &
wait
echo "$(date +%T) T2: plain and carried restart from stage 250's s6"
S6=$T/runs/${P}_s6/model.pt
WARM=stage259/warm.py THREADS=3 bash $T/runai_warm.sh t2_plain $B 100 50 $FLAGS --seed 1006 --init-run $S6 &
WARM=stage259/warm.py THREADS=3 bash $T/runai_warm.sh t2_carry $B 100 50 $FLAGS --seed 1006 --init-run $S6 --carry-state &
wait
echo "$(date +%T) T3: a second carried block"
WARM=stage259/warm.py THREADS=3 bash $T/runai_warm.sh t3_carry2 $B 100 50 $FLAGS --seed 2006 \
    --init-run $T/runs/t2_carry/model.pt --carry-state
echo "$(date +%T) finished"
