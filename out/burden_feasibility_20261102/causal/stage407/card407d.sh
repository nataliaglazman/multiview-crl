#!/bin/bash
# Stage 407: the running call (the second 50) goes on until 17:45 GMT at the latest (relay of 16:57 GMT), then 10 untrained networks, then part 1b. $1 = process of the running call.
. "$(dirname "$0")/env407.sh"; export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
END=$(date -u -d "2026-12-28 17:45" +%s); say() { echo "$(date -u '+%F %T') GMT $*"; }
left() { local a=$((END - $(date +%s))); echo $((a > 1 ? a : 1)); }
while kill -0 "$1" 2> /dev/null; do [ "$(left)" -le 1 ] && { kill "$1"; say "STOPPED at 17:45: second 50"; exit 1; }; sleep 1; done
[ "$(ls $S/out/codes | wc -l)" = 100 ] || { say "STOPPED: not 100 codes"; exit 1; }
say "part 1: 100 codes"
timeout "$(left)" $PY $S/check407.py codes $S/out --bank $BANK --untrained $(cat $S/runs10.txt) || { say "STOPPED: untrained codes"; exit 1; }
say "untrained coded"
timeout "$(left)" $PY $S/check407_spot.py codes || { say "STOPPED: part 1b's codes"; exit 1; }
say "part 1b coded"; say "OFF THE CARD"
