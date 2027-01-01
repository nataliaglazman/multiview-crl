#!/bin/bash
# Stage 305: ends when both waiters have ended, or when neither job's log nor the saved pieces have changed for 25 minutes (the
# block reader of the first job script prints nothing for up to 20). Read-only; prints every change it sees.
cd "$(dirname "$0")" || exit 1
A=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni old= since=$(date +%s)
while kill -0 "$(cat wait.pid)" 2> /dev/null || kill -0 "$(cat wait_agree.pid)" 2> /dev/null; do
    now=$(timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "cd $A; echo \"starts \$(grep -c 'scoring on' logs/stage305_score2.log), \
pieces \$(ls stage305/parts 2> /dev/null | grep -c pkl), log \$(tail -n 1 stage305/logs/score.log | cut -c1-60), job \$(tail -n 1 logs/stage305_score2.log | cut -c1-60), \
seed check \$(tail -n 1 logs/stage305_agree.log 2> /dev/null | cut -c1-80)\"" 2> /dev/null)
    if [ -n "$now" ] && [ "$now" != "$old" ]; then echo "$(date '+%F %T') $now"; old=$now since=$(date +%s); fi
    if [ $(($(date +%s) - since)) -gt 1500 ]; then echo "$(date '+%F %T') NO CHANGE for 25 minutes"; exit 0; fi
    sleep 60
done
echo "$(date '+%F %T') both waiters have ended"
