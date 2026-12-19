#!/bin/bash
# Stage 259 on CREATE, before any real block: N trainers side by side for 200 steps each, from stage 250's models,
# with the real wrapper, trainer copy, flags and bank (names speedN_sSEED; nothing of the chain is touched).
# Prints each trainer's first evaluation (to compare with stage 250's last one, read on the Run:ai A100) and its
# seconds per step over steps 101-200 (to compare five trainers with ten on one GPU).
#   bash out/burden_feasibility_20261102/stage259/preflight.sh N
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100
FLAGS="--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3 --patch-weight 0"
FLAGS="$FLAGS --content-units 8 --contrastive-loss-type infonce --predict-weight 1"
N=$1
seeds=$(echo 11 12 13 14 15 6 7 8 9 10 | cut -d' ' -f1-"$N")
start=$(date +%s)
for seed in $seeds; do
    WARM=stage259/warm.py THREADS=3 bash $D/runai_warm.sh "speed${N}_s$seed" "$D/bank_causal_nofield_fixedpos_n20k" 200 100 \
        $FLAGS --seed $((seed + 1000)) --init-run "$D/runs/${P}_s$seed/model.pt" --carry-state &
done
wait
echo "preflight with $N trainers: $(($(date +%s) - start)) seconds in all"
for seed in $seeds; do
    f=$D/logs/speed${N}_s$seed.log
    r100=$(grep -a "^step   100 global" "$f" | tail -1 | sed 's/.* \([0-9.]*\)s\/step.*/\1/')
    r200=$(grep -a "^step   200 global" "$f" | tail -1 | sed 's/.* \([0-9.]*\)s\/step.*/\1/')
    rate=$(awk -v a="${r100:-0}" -v b="${r200:-0}" 'BEGIN { printf "%.2f", (200 * b - 100 * a) / 100 }')
    echo "s$seed: $(grep -aqx DONE "$f" && echo DONE || echo NOT-DONE) | steps 101-200: $rate s/step | $(grep -a '^carried from' "$f" | sed 's/.*: //') | $(grep -a '^step     0 code volume' "$f" | cut -c1-118)"
done
grep -a -l Traceback $D/logs/speed${N}_s*.log 2> /dev/null | head -3
