#!/bin/bash
# Stage 398: lets stage 407's short job (approved by Natalia) go on the card before the landscapes (the assistant's note of 28 Dec 16:13 and 16:56 GMT).
# The running chain398.sh is not edited. When it has read A it only waits for an empty card (3 minutes at least); then this script ends it and does its last part itself, unchanged but for the hold:
# the landscapes start when a process of stage 407 has been on the card and is gone, or at 17:45 GMT, and in both cases only on a card that was empty for 3 minutes. Stage 407 is only looked at.
#   TRAIN398=yes bash hold398.sh CHAIN_PID
set -uo pipefail
cd "$(dirname "$0")" || exit 1
[ "${TRAIN398:-}" = yes ] && [ $# = 1 ] && grep -q chain398.sh "/proc/$1/cmdline" || { echo "needs the yes and the chain's process number"; exit 1; }
CHAIN=$1 LATEST=$(date -u -d "2026-12-28 17:45" +%s) seen=0
say() { echo "$(date -u '+%F %T') GMT $*"; }
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader; }
look() { local p; for p in $(apps); do tr '\0' ' ' < "/proc/$p/cmdline" 2> /dev/null | grep -q stage407 && { [ $seen = 1 ] || say "stage 407 is on the card"; seen=1; }; done; }
empty() { local k; for k in $(seq 18); do look; [ -z "$(apps)" ] || return 1; sleep 10; done; }
fine() { grep -q FROZEN frozen_at.txt && sha256sum -c --quiet rules.sha256 && sha256sum -c --quiet tested.sha256; }
say "hold ready, chain $CHAIN"
until grep -qE "A IS READ|A'S READING FAILED|STOPPED" chain.log; do look; sleep 5; done
grep -q STOPPED chain.log && { say "the chain stopped by itself: nothing to hold"; exit 1; }
grep -q "B starts" chain.log && { say "the landscapes run already: nothing to hold"; exit 1; }
kill "$CHAIN" && sleep 2 && ! kill -0 "$CHAIN" 2> /dev/null || { say "the chain could not be ended: it goes on by itself"; exit 1; }
say "the chain has ended after A; the landscapes wait for stage 407, at the latest until 17:45 GMT" | tee -a chain.log
exec 9> chain.lock; flock -w 60 9 || { say "STOPPED: the lock is taken" | tee -a chain.log; exit 1; }
until [ $seen = 1 ] || [ "$(date +%s)" -ge "$LATEST" ]; do look; sleep 5; done
until empty; do sleep 5; done
fine || { say "STOPPED: a file changed" | tee -a chain.log; exit 1; }
say "B starts (stage 407 seen on the card: $seen)" | tee -a chain.log
( . ./env398.sh; cd - > /dev/null; $PY land398.py train && $PY land398.py answer ) > land.log 2>&1 && say "B IS READ" >> chain.log || say "B FAILED" >> chain.log
say "CHAIN DONE" >> chain.log
