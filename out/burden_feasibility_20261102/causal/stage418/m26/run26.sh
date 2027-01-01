#!/bin/bash
# Attempt 26 on the lab PC, one network after the other. Only with Natalia's own yes:   YES26="time of Natalia's message" bash run26.sh first|rest
. "$(dirname "$0")/env26.sh"; cd /home/ng24/projects/multiview-crl || exit 1
[ -n "${YES26:-}" ] || { echo "Natalia's own yes is missing: nothing is trained"; exit 1; }
(cd $H && sha256sum -c --quiet frozen_26.sha256) || { echo "a frozen file changed"; exit 1; }
echo 500 > /proc/self/oom_score_adj; export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
B=$D/bank_causal_nofield_fixedpos_s302a
name() { echo ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_$([ $1 = none ] || echo second${1}418_)nb1999_codebatch_predict0_c512_20k_s$2; }
one() {
    n=$(name $1 $2); grep -qx DONE $D/logs/$n.log 2> /dev/null && return
    [ -e $D/runs/$n ] && { echo "$n exists and is not finished: look first"; exit 1; }
    t=$SECONDS; echo "$(date -u '+%F %T') GMT start $n (yes: $YES26)"
    $PY $H/run26.py train $1 $H/targets26.npz $B $D/runs/$n cold 20000 2000 --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours 1999 --jitter 2 --rotate 3 \
        --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --seed $2 --keep-checkpoints > $D/logs/$n.log 2>&1
    echo "$n $((SECONDS - t)) s, $(tail -n 1 $D/logs/$n.log | cut -c1-120)" | tee -a $H/seconds.txt
    grep -qx DONE $D/logs/$n.log || exit 1
}
case "$1" in
    first) for x in "none 8" "own 6" "other 6"; do one $x; done ;;
    rest) for x in ${2//,/ }; do one ${x%:*} ${x#*:}; done ;;   # own:7,own:8,other:7,other:8, less those that the rule stops
esac
echo TRAINED
