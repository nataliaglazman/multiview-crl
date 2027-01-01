#!/bin/bash
# Stage 326: starts the test once the long pilot allows it (the user's OK: "Run it all", 23 Dec 09:41, and "Train longer", 12:03: 50,000
# steps). In order: a copy of the bank on this PC's fast disk (the spinning /data disk cannot feed five runs), the 30 whole-brain runs here,
# the first 20 region runs on Run:ai (g01 and g09, which contain the spot; NOTES.md, 23 Dec 20:28), the watcher that reads them. The other
# 14 regions follow with rest326.sh, if the first part says so. Each step checks the one before it; nothing is started twice.
#   bash causal/stage326/go326.sh s326a20 FOLDER      FOLDER: on the fast disk, for the copy (3.4 GB)
set -euo pipefail
cd "${ROOT:-/home/ng24/projects/multiview-crl}"   # ROOT: only for a rehearsal
TAG=${1:?usage: go326.sh TAG FOLDER} FAST=${2:?FOLDER}
D=out/burden_feasibility_20261102
S=$D/causal/stage326
B=bank_causal_nofield_fixedpos_$TAG
SLOW=/data/natalia/synthetic_banks/stage326/$B
say() { echo "$(date '+%F %T') $*"; }
why=$(bash $S/allowed326.sh $TAG) || { say "the pilots do not allow the test: $why"; exit 1; }
say "the pilots allow the test: $why"
[ ! -e $S/long_whole.pid ] || { say "the whole-brain runs were already started (long_whole.pid)"; exit 1; }
LOG=$S/logs/long_whole_${TAG#s326}.log
DRY=1 bash $S/submit326.sh $TAG first > $S/logs/submit_dry.log 2>&1 || { tail -n 2 $S/logs/submit_dry.log; exit 1; }
say "the submission's checks pass"
if [ ! -e "$FAST/$B/bank326.json" ]; then
    [ "$(df --output=avail -B1G "$FAST" | tail -n 1 | tr -d ' ')" -ge 7 ] || { say "less than 7 GB free on the fast disk"; exit 1; }
    mkdir -p "$FAST/$B.part"
    cp "$SLOW"/* "$FAST/$B.part/"
    for f in "$SLOW"/*; do cmp "$f" "$FAST/$B.part/$(basename "$f")" || { say "the copy of $(basename "$f") differs"; exit 1; }; done
    mv "$FAST/$B.part" "$FAST/$B"
fi
ln -sfn "$FAST/$B" $D/$B
say "$D/$B now points at a checked copy on the fast disk (the original stays at $SLOW)"
setsid nohup bash -c "$(cat $S/long326.sh)" long326.sh whole $TAG > $LOG 2>&1 < /dev/null &
echo $! > $S/long_whole.pid
sleep 3
kill -0 "$(cat $S/long_whole.pid)" || { say "the whole-brain runs did not start: $(tail -n 1 $LOG)"; exit 1; }
say "the 30 whole-brain runs are started here (PID $(cat $S/long_whole.pid), log $LOG)"
SENT=$S/logs/submit_${TAG}_first.log
bash $S/submit326.sh $TAG first > $SENT 2>&1 || { say "the submission stopped: $(tail -n 2 $SENT)"; exit 1; }
tail -n 1 $SENT
grep "^SUBMIT FAILED" $SENT || true   # not the printed first command, which holds these words too
setsid nohup bash -c "$(cat $S/wait326.sh)" wait326.sh $TAG first > $S/logs/wait_${TAG}_first.log 2>&1 < /dev/null &
echo $! > $S/wait.pid
say "the watcher is started (PID $(cat $S/wait.pid), log logs/wait_${TAG}_first.log)"
