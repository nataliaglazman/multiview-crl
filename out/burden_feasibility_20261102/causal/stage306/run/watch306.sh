#!/bin/bash
# Follows burden-s306-c64 from the Mac, one short look every 10 minutes; changes nothing. Ends when the job is DONE, reports a failure, or shows no new line for 90 minutes.
L=${1:-/private/tmp/claude-502/s/794991359170/scratchpad/work/rules/wide/s306/run/watch.log}; old=; same=0
while :; do
    now=$(ssh -o BatchMode=yes -o ConnectTimeout=20 mark-pc 'ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "cd /nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102; ls stage306/DONE_c64 2>/dev/null; tail -n 2 stage306/logs/c64.log; tail -q -n 1 logs/*_c64_60k_a100_s*.log; cat stage306/logs/exits.txt 2>/dev/null | tail -3"' 2>&1)
    printf '%s\n%s\n\n' "$(date '+%F %T')" "$now" >> "$L"
    if grep -q "DONE_c64" <<< "$now"; then echo "DONE"; tail -n 12 "$L"; exit 0; fi
    if grep -qE "REFUSED|did not finish|not every run finished|failed$" <<< "$now"; then echo "TROUBLE"; tail -n 14 "$L"; exit 1; fi
    if [ "$now" = "$old" ]; then same=$((same + 1)); else same=0; fi; old=$now
    [ $same -ge 9 ] && { echo "NO NEW LINE FOR 90 MINUTES"; tail -n 14 "$L"; exit 2; }
    sleep 600
done
