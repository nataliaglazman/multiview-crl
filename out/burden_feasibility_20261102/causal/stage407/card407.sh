#!/bin/bash
# Stage 407: waits for stage 398's five trainers to leave the card, then codes of part 1, 10 untrained networks and, if their people are drawn, part 1b. One run, at most 25 minutes on the card.
# Every process on the card has "stage407" in its command line: hold398.sh looks for that.
. "$(dirname "$0")/env407.sh"; export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
exec 9> $S/card.lock; flock -n 9 || exit 1
say() { echo "$(date -u '+%F %T') GMT $*"; }
late() { [ "$(date -u +%H%M)" -ge 1725 ]; }
say "waiting for the card"
until ! pgrep -f 'stage267/warm.py .*quiet398' > /dev/null && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do late && { say "STOPPED: too late, the card is not ours"; exit 1; }; sleep 3; done
grep -q "B starts" $D/causal/stage398/hold.log && { say "STOPPED: the landscapes have started"; exit 1; }
grep -q "PRACTICE OK" $S/practice_ok.txt || { say "STOPPED: the practice codes are not cleared"; exit 1; }
say "on the card; free MB: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)"; start=$SECONDS
left() { echo $((1500 - SECONDS + start)); }
timeout "$(left)" $PY $S/check407.py codes $S/out --bank $BANK $(cat $S/runs100.txt) || { say "STOPPED: part 1's codes"; exit 1; }
say "part 1 coded, $((SECONDS - start)) s"
timeout "$(left)" $PY $S/check407.py codes $S/out --bank $BANK --untrained $(cat $S/runs10.txt) || { say "STOPPED: untrained codes"; exit 1; }
say "untrained coded, $((SECONDS - start)) s"
if [ -f $S/out_s302a/draw.json ] && [ -f $S/out_s283h/draw.json ]; then
    timeout "$(left)" $PY $S/check407_spot.py codes || { say "STOPPED: part 1b's codes"; exit 1; }
    say "part 1b coded, $((SECONDS - start)) s"
else say "part 1b's people are not drawn yet; not coded"; fi
say "OFF THE CARD after $((SECONDS - start)) s"
