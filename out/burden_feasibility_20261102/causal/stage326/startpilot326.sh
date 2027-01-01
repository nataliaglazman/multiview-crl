#!/bin/bash
# Stage 326: starts the long pilot below 40% (NOTES.md, "The training length changed"), if the pilot before it says so: at 20% once the
# pilot at 40% was "too strong", at 10% once the one at 20% was. Five whole-brain runs here, by long326.sh, started from memory.
#   bash causal/stage326/startpilot326.sh s326a20        (ROOT, DRY=1: only for tests; DRY stops before the start)
set -euo pipefail
cd "${ROOT:-/home/ng24/projects/multiview-crl}"
TAG=${1:?usage: startpilot326.sh s326a20|s326a10}
D=out/burden_feasibility_20261102
S=$D/causal/stage326
stop() { echo "NOT STARTED: $*"; exit 1; }
case $TAG in
    s326a20) grep -q "THE PILOT'S RULE: too strong" $S/pilot/40/read.txt 2> /dev/null || stop "the pilot at 40% does not say 'too strong'" ;;
    s326a10) grep -qE "THE PILOT'S RULE: (too strong|sulcal width is .*the next lower strength follows)" $S/pilot/20/early.txt $S/pilot/20/read.txt 2> /dev/null || stop "the pilot at 20% does not send us to 10%" ;;
    *) stop "unknown bank $TAG" ;;
esac
if [ $TAG = s326a10 ]; then   # its gate fails for the regions (NOTES.md, 23 Dec 17:12); this pilot sees whole scans only
    python3 $S/whole_shown.py $S/gates/$TAG/gates.json || stop "the whole scans at 10% do not show both features"
else
    head -n 1 $S/gates/$TAG/gates.txt 2> /dev/null | grep -q "passes$" || stop "the gate on $TAG's scans has not passed"
fi
bank=$D/bank_causal_nofield_fixedpos_$TAG
[ "$(ls $bank/ 2> /dev/null | wc -l)" = 17 ] || stop "$bank has not 17 files"
case $(readlink -f $bank) in /data/*) stop "$bank is on the slow disk: five runs would wait for it" ;; esac
if [ -e $S/long_pilot.pid ] && kill -0 "$(cat $S/long_pilot.pid)" 2> /dev/null; then stop "a long pilot is running (PID $(cat $S/long_pilot.pid))"; fi
if [ -e $S/run_pilot.pid ] && kill -0 "$(cat $S/run_pilot.pid)" 2> /dev/null; then stop "the pilot at 40% is still running"; fi
LOG=$S/logs/long_pilot_${TAG#s326}.log
[ ! -e $LOG ] || stop "$LOG exists"
[ "${DRY:-0}" != 1 ] || { echo "would start: five runs on $bank ($(readlink -f $bank))"; exit 0; }
setsid nohup bash -c "$(cat $S/long326.sh)" long326.sh pilot $TAG > $LOG 2>&1 < /dev/null &
echo $! > $S/long_pilot.pid
sleep 5
kill -0 "$(cat $S/long_pilot.pid)" || stop "$(tail -n 1 $LOG)"
echo "$(date '+%F %T') the long pilot on $TAG is started (PID $(cat $S/long_pilot.pid), log $LOG)"
