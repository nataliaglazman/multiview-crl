#!/bin/bash
# Only looks. Ends when burden-s482-graph has started; or when the cluster's service that makes pods has answered for five minutes in a row and the job has still not started five minutes later; or after three hours.
# Every change goes to service.log.   bash alarm482.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1
source "${RES482:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage368/resources.sh}"
NAP=${NAP482:-30} good=0 last=
say() { echo "$(TZ=GMT date '+%F %T') $*" | tee -a service.log; }
for _ in $(seq 360); do
    now=$(remote "if timeout 5 bash -c 'exec 3<>/dev/tcp/10.102.5.216/443' 2> /dev/null; then echo answers; else echo refuses; fi; grep -q 'START stage 482' $R/adni/logs/stage482.log 2> /dev/null && echo started" < /dev/null 2> /dev/null)
    case "$now" in *started*) say "THE JOB HAS STARTED"; exit 0;; answers*) good=$((good + 1)) state=answers;; refuses*) good=0 state=refuses;; *) good=0 state="unknown: no connection to the head node";; esac
    [ "$state" = "$last" ] || say "service $state"
    last=$state
    [ $good -eq 10 ] && say "service steady for ten looks"
    [ $good -ge 20 ] && { say "STEADY BUT THE JOB HAS NOT STARTED"; exit 2; }
    sleep "$NAP"
done
say "STILL DOWN AFTER THREE HOURS"; exit 3
