#!/bin/bash
# Stage 407, second round: when the card has been empty for 5 minutes and no chain waits for it: groups a, b, c. Between calls it stops if another process is on the card. At most 35 minutes; not started after 19:30 GMT.
. "$(dirname "$0")/env407.sh"; export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
exec 9> $S/card2.lock; flock -n 9 || exit 1
say() { echo "$(date -u '+%F %T') GMT $*"; }
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader; }
chains() { pgrep -af '^(/usr/bin/)?bash [^ ]*(chain|hold|card|run|queue|train)[^ ]*\.sh' | grep -vE 'stage407|\$0' ; }
empty() { local k; for k in $(seq 30); do [ -z "$(apps)" ] && [ -z "$(chains)" ] || return 1; sleep 10; done; }
say "waiting for the card"
until empty; do [ "$(date -u +%H%M)" -ge 1930 ] && { say "STOPPED: 19:30 and the card is not free"; exit 1; }; sleep 5; done
say "on the card"; T0=$(date +%s)
left() { local a=$((2100 - $(date +%s) + T0)); echo $((a > 1 ? a : 1)); }
for part in a_residual a_scanonly b_residual c_residual c_scanonly; do
    [ -z "$(apps)" ] && [ -z "$(chains)" ] || { say "GIVEN BACK before $part: somebody needs the card"; break; }
    if [ "${part#*_}" = residual ]; then timeout "$(left)" $PY $S/check407.py codes $S/out2 --bank $BANK $(cat $S/runs2_$part.txt); else timeout "$(left)" $PY $S/codes2_scanonly.py $S/out2 $(cat $S/runs2_$part.txt); fi || { say "STOPPED: $part"; break; }
    say "$part coded, $(($(date +%s) - T0)) s"
done
say "OFF THE CARD after $(($(date +%s) - T0)) s"
