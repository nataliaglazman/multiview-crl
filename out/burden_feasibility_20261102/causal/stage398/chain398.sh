#!/bin/bash
# Stage 398: waits until stage 394's training has ended and the card has been empty for 3 minutes, then A (train, read), then B (train, read). Each step once.    TRAIN398=yes bash chain398.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1
[ $# = 0 ] && [ "${TRAIN398:-}" = yes ] || { echo "no arguments, and only after Natalia's yes"; exit 1; }
exec 9> chain.lock; flock -n 9 || { echo "it is running already"; exit 1; }
say() { echo "$(date -u '+%F %T') GMT $*"; }
empty() { local k; for k in 1 2 3 4 5 6; do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || return 1; sleep 30; done; }
fine() { grep -q FROZEN frozen_at.txt && sha256sum -c --quiet rules.sha256 && sha256sum -c --quiet tested.sha256; }
fine || { say "STOPPED: the rules or the code are not the frozen ones"; exit 1; }
say "waiting for stage 394"
until grep -q TRAINED ../stage394/run.log; do sleep 20; done
until empty; do sleep 20; done
say "the card is free"
bash run398.sh || { say "STOPPED: A's training"; exit 1; }
[ "$(grep -lx DONE ../../logs/*s302a_quiet398_*.log | wc -l)" = 5 ] || { say "STOPPED: not all five runs ended"; exit 1; }
( . ./env398.sh; T=1; $PY $S/score398.py bundles && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY $S/score398.py read --workers 6 ) > read.log 2>&1 && say "A IS READ" || say "A'S READING FAILED"
until empty; do sleep 20; done
fine || { say "STOPPED: a file changed"; exit 1; }
say "B starts"
( . ./env398.sh; cd - > /dev/null; $PY land398.py train && $PY land398.py answer ) > land.log 2>&1 && say "B IS READ" || say "B FAILED"
say "CHAIN DONE"
