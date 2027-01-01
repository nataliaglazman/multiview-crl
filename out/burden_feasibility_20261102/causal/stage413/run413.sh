#!/bin/bash
# Stage 413, part 1 (RULES.md): stage 398's run398.sh with 512 numbers; both scans of a seed together, seed after seed.   TRAIN413=yes bash run413.sh       DRY=1 prints the commands
set -uo pipefail
cd "$(dirname "$0")" || exit 1; H=$PWD
[ "${DRY:-0}" = 1 ] || { [ "${TRAIN413:-}" = yes ] && sha256sum -c --quiet frozen.sha256 || { echo "not approved, or not the frozen files"; exit 1; }; }
T=3; . ../stage398/env398.sh; H=$D/causal/stage413
WARM=$D/causal/stage267/warm.py; echo 500 > /proc/self/oom_score_adj
[ "$(sha256sum $WARM | cut -c1-12)" = cee2a4d38d02 ] || { echo "warm.py changed"; exit 1; }
for s in 6 7 8 9 10; do
    for try in 1 2; do
        for kind in _quiet398 ""; do
            n=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a${kind}_nb1999_codebatch_predict0_c512_20k_s$s
            cmd=("$PY" "$WARM" "$D/bank_causal_nofield_fixedpos_s302a$kind" "$D/runs/$n" cold 20000 2000 --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours 1999
                --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --seed "$s" --keep-checkpoints)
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
    [ "${DRY:-0}" = 1 ] || echo "$(date -u '+%F %T') GMT PAIR $s: $(grep -lx DONE $D/logs/*s302a*_c512_20k_s$s.log | wc -l) of 2 runs end in DONE"
done
[ "${DRY:-0}" = 1 ] || echo "$(date -u '+%F %T') GMT TRAINED"
