#!/bin/bash
# The cluster's service that makes pods refused connections on 31 Dec from 09:37 GMT on (three jobs of stage 483 died without a pod). This waits until it answers twice in a row,
# sends stage 482's one job (go482.sh, which sends once), says whether it really started, and waits for its last line. Never sends a second time.   bash wait482.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1
source "${RES482:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage368/resources.sh}"
GO=${GO482:-go482.sh} NAP=${NAP482:-30} LOG=$R/adni/logs/stage482.log SERVICE=10.102.5.216/443
say() { echo "$(TZ=GMT date '+%F %T') $*"; }
exec 9> lock_wait; flock -n 9 || { say "another waiter runs"; exit 1; }
if [ ! -e submitted.txt ]; then
    good=0 last=
    for _ in $(seq $((8 * 3600 / 30))); do # eight hours at most
        if remote "timeout 5 bash -c 'exec 3<>/dev/tcp/$SERVICE'" < /dev/null 2> /dev/null; then good=$((good + 1)) now=answers; else good=0 now="does not answer"; fi
        [ "$now" = "$last" ] || say "the service that makes pods $now"
        last=$now; [ $good -ge 2 ] && break
        sleep "$NAP"
    done
    [ $good -ge 2 ] || { say "NOT SENT: no answer in eight hours"; exit 1; }
    bash "$GO" || { say "NOT SENT: $GO stopped"; exit 1; }
    say "sent"
fi
started= n=0
for _ in $(seq $((4 * 3600 / 30))); do # four hours at most for the start and the 15 minutes of work
    sleep "$NAP"
    end=$(remote "cat $LOG 2> /dev/null" < /dev/null)
    if [ -z "$started" ] && grep -q 'START stage 482' <<< "$end"; then started=1; say "it runs: $(grep -m 1 'START stage 482' <<< "$end" | cut -c1-150)"; fi
    m=$(grep -c . <<< "$end"); [ "$m" -gt "$n" ] && { tail -n +$((n + 1)) <<< "$end" | cut -c1-260; n=$m; }
    tail -n 1 <<< "$end" | grep -qE 'JOB (DONE|FAILED)' && { say "ended"; exit 0; }
    if [ -z "$started" ] && remote "runai training standard describe burden-s482-graph --project nglazman 2>&1" < /dev/null | grep -q 'failed calling webhook'; then say "SENT BUT NEVER STARTED: the service refused again; nothing is sent a second time"; exit 1; fi
done
say "no last line after four hours"; exit 1
