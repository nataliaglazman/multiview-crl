#!/bin/bash
# Stage 399 (rules: rules_frozen.md): waits for the card, then round after round (bank, five trainings, codes, look), until 4 of 5 chains hold the spot or round 5 is read. Lab PC only.
#   nohup setsid bash run399.sh > run.log 2>&1 &        run again after a stop, it goes on with what is not done
#   rehearsal: STEPS399=60 CHAINS399="6 7" (never waits, writes smoke/)
set -uo pipefail
cd "$(dirname "$0")" || exit 1
HERE=$PWD; T=3; . ./env399.sh
exec 9> $S/run.lock; flock -n 9 || { echo "it is running already"; exit 1; }
say() { echo "$(date -u '+%F %T') GMT $*"; }
STEPS=${STEPS399:-20000} CHAINS=${CHAINS399:-6 7 8 9 10} TAG="" EVERY=2000 OUT=$S; real=yes
[ "$STEPS" = 20000 ] || { real="" TAG=smoke_ EVERY=$((STEPS / 2)) OUT=$S/smoke; mkdir -p $OUT; }
fine() { [ -z "$real" ] || (cd $S && sha256sum -c --quiet rules.sha256 && sha256sum -c --quiet tested.sha256) || { say "STOPPED: the rules or the code are not the frozen ones"; exit 1; }; }
WARM=$D/causal/stage267/warm.py
[ "$(sha256sum $WARM | cut -c1-12)" = cee2a4d38d02 ] || { say "STOPPED: stage 267's warm.py changed"; exit 1; }
others() { pgrep -f "(chain398|run398|land398|score398|scenes398|quiet398)[.](sh|py)" > /dev/null; }
wait_card() { # stage 398's chain has ended, and the card has been empty for 5 minutes (30 if the chain stopped before its end: its owner may start it again)
    [ -n "$real" ] || return 0
    local k=0 said="" need
    while :; do
        tail -n 1 $D/causal/stage398/chain.log | grep -q "CHAIN DONE" && need=10 || need=60
        if others || [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>&1)" ]; then k=0; [ -n "$said" ] || { say "waiting for the card"; said=1; }; else k=$((k + 1)); fi
        ((k >= need)) && break
        sleep 30
    done
    say "the card is free"
}
for r in 3 4 5; do
    [ -s $OUT/run/look_$r.json ] && { $PY $S/score399.py stop $r && { say "ENDED after round $r (read before)"; exit 0; }; continue; }
    fine; wait_card
    say "round $r: leftovers"
    OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 $PY $S/peel399.py bank $r >> $OUT/bank_$r.log 2>&1 || { say "STOPPED: leftovers of round $r: $(tail -n 1 $OUT/bank_$r.log | cut -c1-200)"; exit 1; }
    wait_card
    for try in 1 2; do
        for a in $CHAINS; do
            s=$((a + 5 * r - 5)) bank=$D/bank_causal_nofield_fixedpos_s302a_left399_${TAG}a${a}_r$r
            n=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_left399_${TAG}a${a}_r${r}_nb1999_codebatch_predict0_c11_20k_s$s log=$D/logs/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_left399_${TAG}a${a}_r${r}_nb1999_codebatch_predict0_c11_20k_s$s.log
            grep -qx DONE $log 2> /dev/null && continue
            [ -e $D/runs/$n ] && ! grep -q "stage 399" $log && { say "STOPPED: $n is not this stage's"; exit 1; }
            cmd=("$PY" "$WARM" "$bank" "$D/runs/$n" cold $STEPS $EVERY --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours 1999 --jitter 2 --rotate 3 --patch-weight 0
                --contrastive-loss-type infonce --predict-weight 0 --content-units 11 --seed "$s" --keep-checkpoints)
            rm -rf "${D:?}/runs/$n"; say "start $n"
            { echo "$(date '+%F %T') $n on $(hostname): stage 399, warm.py cee2a4d38d02, ${cmd[*]:1}"; "${cmd[@]}"; } > $log 2>&1 9>&- &
        done
        wait
    done
    for a in $CHAINS; do grep -qx DONE $D/logs/*s302a_left399_${TAG}a${a}_r${r}_*.log || { say "STOPPED: chain $a, round $r did not end well"; exit 1; }; done
    say "round $r: trained"
    $PY $S/peel399.py codes $r >> $OUT/codes_$r.log 2>&1 || { say "STOPPED: codes of round $r"; exit 1; }
    fine
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY $S/score399.py look $r --workers 6 > $OUT/look_$r.log 2>&1 || { say "STOPPED: reading of round $r: $(tail -n 1 $OUT/look_$r.log | cut -c1-200)"; exit 1; }
    say "round $r: $(grep '^LOOK' $OUT/look_$r.log)"
    $PY $S/score399.py stop $r && { say "ENDED after round $r"; exit 0; }
done
say "ENDED after round 5"
