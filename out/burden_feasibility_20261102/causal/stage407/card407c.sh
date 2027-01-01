#!/bin/bash
# Stage 407: waits for stage 398's five trainers to leave the card and for 300 people, then the practice codes, the 100 codes of part 1 (two calls of 50) and 10 untrained networks. Ends by 17:45 GMT and after 25 minutes at most.
# Every process on the card has "stage407" in its command line: hold398.sh looks for that.
. "$(dirname "$0")/env407.sh"; export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
exec 9> $S/card.lock; flock -n 9 || exit 1
END=$(date -u -d "2026-12-28 17:45" +%s)
say() { echo "$(date -u '+%F %T') GMT $*"; }
trainers() { pgrep -f 'stage267/warm.py .*quiet398' > /dev/null; }
say "waiting for the card and for 300 people"
until ! trainers && grep -q '"people": 300' $S/out/draw.json 2> /dev/null; do [ "$(date +%s)" -ge $((END - 300)) ] && { say "STOPPED: too late, the card is not ours"; exit 1; }; sleep 3; done
grep -q "B starts" $D/causal/stage398/hold.log && { say "STOPPED: the landscapes have started"; exit 1; }
say "on the card; free MB: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)"; start=$SECONDS; T0=$(date +%s)
left() { local a=$((END - $(date +%s))) b=$((1500 - $(date +%s) + T0)); [ $a -lt $b ] && echo $((a > 1 ? a : 1)) || echo $((b > 1 ? b : 1)); }
P=$D/runs/ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c10_20k_a100
timeout "$(left)" $PY $S/check407.py codes $S/practice300 --bank $BANK ${P}_s36 ${P}_s37 ${P}_s38 || { say "STOPPED: practice"; exit 1; }
say "practice coded, $((SECONDS - start)) s"
for part in 1,50 51,100; do
    timeout "$(left)" $PY $S/check407.py codes $S/out --bank $BANK $(sed -n "${part}p" $S/runs100.txt) || { say "STOPPED: part 1's codes, lines $part"; exit 1; }
    say "part 1, lines $part coded, $((SECONDS - start)) s"
done
timeout "$(left)" $PY $S/check407.py codes $S/out --bank $BANK --untrained $(cat $S/runs10.txt) || { say "STOPPED: untrained codes"; exit 1; }
say "untrained coded, $((SECONDS - start)) s"
say "OFF THE CARD after $((SECONDS - start)) s"
