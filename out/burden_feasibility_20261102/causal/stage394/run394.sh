#!/bin/bash
# Stage 394 (rules: rules_frozen.md): five second networks on the leftovers, side by side on the lab PC's card. Wr's command (stage 302's wr302.sh) but for the bank, the seed and the name.
#   bash run394.sh first|second      first: A = 6..10 with P = 11..15; second (only after 2 or 3 of 5): A = 11..15 with P = 6..10        DRY=1 prints the commands
set -uo pipefail
cd "$(dirname "$0")" || exit 1
sha256sum -c rules.sha256 > /dev/null || { echo "the rules are not frozen, or changed"; exit 1; }
T=3; . ./env394.sh
case ${1:-} in first) A="6 7 8 9 10" by=5 ;; second) A="11 12 13 14 15" by=-5 ;; *) echo "first or second"; exit 1 ;; esac
WARM=$D/causal/stage267/warm.py
[ "$(sha256sum $WARM | cut -c1-12)" = cee2a4d38d02 ] || { echo "stage 267's warm.py changed"; exit 1; }
for try in 1 2; do
    for a in $A; do
        s=$((a + by)) bank=$D/bank_causal_nofield_fixedpos_s302a_left394_a$a
        n=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_left394_a${a}_nb1999_codebatch_predict0_c11_20k_s$s
        cmd=("$PY" "$WARM" "$bank" "$D/runs/$n" cold 20000 2000 --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours 1999 --jitter 2 --rotate 3 --patch-weight 0
            --contrastive-loss-type infonce --predict-weight 0 --content-units 11 --seed "$s" --keep-checkpoints)
        [ "${DRY:-0}" = 1 ] && { [ $try = 1 ] && echo "${cmd[*]}"; continue; }
        [ -s "$bank/DONE" ] && [ -s "$bank/look.json" ] || { echo "$bank is not built and looked at"; exit 1; }
        grep -qx DONE "$D/logs/$n.log" 2> /dev/null && continue
        [ -e "$D/runs/$n" ] && ! grep -q "stage 394" "$D/logs/$n.log" && { echo "$n is not this stage's"; exit 1; }
        rm -rf "${D:?}/runs/$n"; echo "$(date '+%F %T') start $n"
        { echo "$(date '+%F %T') $n on $(hostname): stage 394, warm.py cee2a4d38d02, ${cmd[*]:1}"; "${cmd[@]}"; } > "$D/logs/$n.log" 2>&1 &
    done
    wait
done
[ "${DRY:-0}" = 1 ] && exit 0
echo "$(date '+%F %T') TRAINED: $(grep -lx DONE $D/logs/*s302a_left394_a*.log | wc -l) runs end in DONE"
