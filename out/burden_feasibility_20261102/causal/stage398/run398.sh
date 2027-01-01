#!/bin/bash
# Stage 398, part A (rules: RULES.md): five networks on the changed scans, side by side on the lab PC's card. Stage 302's command for Wr (random batches), word for word but for the bank and the run's name.
#   TRAIN398=yes bash run398.sh        only after Natalia's yes and with the rules frozen          DRY=1 prints the commands and does nothing else
set -uo pipefail
cd "$(dirname "$0")" || exit 1
[ $# = 0 ] || { echo "no arguments"; exit 1; }
if [ "${DRY:-0}" != 1 ]; then
    [ "${TRAIN398:-}" = yes ] || { echo "not without Natalia's yes"; exit 1; }
    grep -q FROZEN frozen_at.txt && sha256sum -c --quiet rules.sha256 && sha256sum -c --quiet tested.sha256 || { echo "the rules or the code are not the frozen ones"; exit 1; }
    [ -s /data/natalia/stage398/bank/DONE ] || { echo "the bank is not built"; exit 1; }
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "someone uses the card"; exit 1; }
fi
T=3; . ./env398.sh
WARM=$D/causal/stage267/warm.py
[ "$(sha256sum $WARM | cut -c1-12)" = cee2a4d38d02 ] || { echo "stage 267's warm.py changed"; exit 1; }
for try in 1 2; do
    for s in 6 7 8 9 10; do
        n=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_quiet398_nb1999_codebatch_predict0_c11_20k_s$s
        cmd=("$PY" "$WARM" "$D/bank_causal_nofield_fixedpos_s302a_quiet398" "$D/runs/$n" cold 20000 2000 --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours 1999
            --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 11 --seed "$s" --keep-checkpoints)
        [ "${DRY:-0}" = 1 ] && { [ $try = 1 ] && echo "${cmd[*]}"; continue; }
        grep -qx DONE "$D/logs/$n.log" 2> /dev/null && continue
        [ -e "$D/runs/$n" ] && ! grep -q "stage 398" "$D/logs/$n.log" && { echo "$n is not this stage's"; exit 1; }
        rm -rf "${D:?}/runs/$n"; echo "$(date -u '+%F %T') GMT start $n"
        { echo "$(date -u '+%F %T') GMT $n on $(hostname): stage 398, warm.py cee2a4d38d02, ${cmd[*]:1}"; "${cmd[@]}"; } > "$D/logs/$n.log" 2>&1 &
    done
    wait
done
[ "${DRY:-0}" = 1 ] && exit 0
echo "$(date -u '+%F %T') GMT TRAINED: $(grep -lx DONE $D/logs/*s302a_quiet398_*.log | wc -l) of 5 runs end in DONE"
