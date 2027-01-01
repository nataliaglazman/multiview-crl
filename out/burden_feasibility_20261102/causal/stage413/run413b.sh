#!/bin/bash
# Stage 413, AMENDMENT.md: seeds 8, 9, 10 turned up with 512 numbers, beside them seeds 6, 7, 8 turned up with 128.   TRAIN413=yes bash run413b.sh PID_OF_run413.sh      DRY=1 prints the commands
set -uo pipefail
cd "$(dirname "$0")" || exit 1
[ "${DRY:-0}" = 1 ] || { [ "${TRAIN413:-}" = yes ] && sha256sum -c --quiet frozen.sha256 frozen_amendment.sha256 || { echo "not approved, or not the frozen files"; exit 1; }; }
T=3; . ../stage398/env398.sh; H=$D/causal/stage413
WARM=$D/causal/stage267/warm.py; echo 500 > /proc/self/oom_score_adj
[ "$(sha256sum $WARM | cut -c1-12)" = cee2a4d38d02 ] || { echo "warm.py changed"; exit 1; }
name() { echo ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_quiet398_nb1999_codebatch_predict0_c$1_20k_s$2; }
HOLD=$D/runs/$(name 512 8)
if [ "${DRY:-0}" != 1 ]; then
    mkdir "$HOLD" && echo "stage 413: placeholder, see AMENDMENT.md" > "$HOLD/PLACEHOLDER" || exit 1
    while kill -0 "$1" 2> /dev/null; do sleep 5; done
    [ "$(grep -c 'PAIR [67]: 2 of 2' $H/train.log)" = 2 ] || { echo "seeds 6 and 7 are not both complete"; exit 1; }
    mv "$HOLD" "$H/placeholder_done" || exit 1
fi
for p in "8 6" "9 7" "10 8"; do
    read -r a b <<< "$p"
    for try in 1 2; do
        for job in "512 $a" "128 $b"; do
            read -r c s <<< "$job"; n=$(name $c $s)
            cmd=("$PY" "$WARM" "$D/bank_causal_nofield_fixedpos_s302a_quiet398" "$D/runs/$n" cold 20000 2000 --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours 1999
                --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units "$c" --seed "$s" --keep-checkpoints)
            [ "${DRY:-0}" = 1 ] && { [ $try = 1 ] && echo "${cmd[*]}"; continue; }
            grep -qx DONE "$D/logs/$n.log" 2> /dev/null && continue
            if [ -e "$D/runs/$n" ]; then
                grep -q "stage 413" "$D/logs/$n.log" 2> /dev/null || { echo "$n is not this stage's"; exit 1; }
                mv "$D/runs/$n" "$D/runs/${n}_broken_$(date -u +%d%b%H%M)"
            fi
            echo "$(date -u '+%F %T') GMT start $n"
            { echo "$(date -u '+%F %T') GMT $n on $(hostname): stage 413, ${cmd[*]:1}"; "${cmd[@]}"; } > "$D/logs/$n.log" 2>&1 &
        done
        wait
    done
    [ "${DRY:-0}" = 1 ] || echo "$(date -u '+%F %T') GMT PAIR $a: $(cat "$D/logs/$(name 512 $a).log" "$D/logs/$(name 128 $b).log" | grep -cx DONE) of 2 runs end in DONE"
done
[ "${DRY:-0}" = 1 ] || echo "$(date -u '+%F %T') GMT TRAINED"
