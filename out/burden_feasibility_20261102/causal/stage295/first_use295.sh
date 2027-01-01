#!/bin/bash
# Stage 295, after the switch to job script 2 (the fourth amendment in NOTES.md): waits for the first time a Run:ai job
# trains under stage 301's copy (mode "use"), or for the first time a run is continued from a save there (mode
# "continue"), so each can be checked on the A100 as early as possible. It only reads.
#   bash out/burden_feasibility_20261102/causal/stage295/first_use295.sh [use|continue]
# Every 5 minutes (EVERY seconds) it reads Run:ai's job logs and run logs and ends when one of these holds:
#   - use: a run log written by the copy has a loss line at step 1,050 or beyond (copy295.py --early can then compare
#     it with the run's earlier log by the cluster's trainer up to step 1,000);
#   - continue: a run log has a "continued on" line and a loss line 100 steps or more past the save it names
#     (copy295.py --early then compares the lines after the save too, where the earlier log reaches that far);
#   - a job log says the copy failed at its start, that its file is not the named one, or that a trainer was killed
#     or exited with an error;
#   - every run of the stage is finished on Run:ai;
#   - MAXH hours have passed (default 12).
set -uo pipefail
MODE=${1:-use}
R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
began=$(date +%s)
while true; do
    out=$(ssh -o BatchMode=yes -o ConnectTimeout=30 aicheadnode "cd $R/logs && bash -s" 2> /dev/null <<'REMOTE'
starts2=$(cat stage295_a*.log | tr -d '\000' | grep -c 'job script 2')
trouble=$(cat stage295_a*.log | tr -d '\000' | grep -cE 'before its first save|is not at|was killed|exited with status')
far=0; made=0; finished=0; cont=0
for l in *fixedpos_s295*_s*.log; do
    [ "$(tail -c 300 "$l" | tr -d '\000' | tail -1)" = DONE ] && finished=$((finished + 1))
    head -c 600 "$l" | head -1 | grep -q 'stage301/warm.py' || continue
    made=$((made + 1))
    last=$(tr -d '\000' < "$l" | grep -aE '^step +[0-9]+ global' | tail -1 | awk '{print $2}')
    [ "${last:-0}" -ge 1050 ] && far=$((far + 1))
    save=$(tr -d '\000' < "$l" | grep -a 'continued on' | tail -1 | sed -n 's/.*save at step \([0-9]*\);.*/\1/p')
    [ -n "$save" ] && [ "${last:-0}" -ge $((save + 100)) ] && cont=$((cont + 1))
done
echo "starts2 $starts2"; echo "trouble $trouble"; echo "made $made"; echo "far $far"; echo "continued $cont"
echo "finished $finished"; echo OK
REMOTE
    )
    if grep -qx OK <<< "$out"; then
        echo "$(date '+%F %H:%M') $(tr '\n' ' ' <<< "$out")"
        get() { awk -v k="$1" '$1 == k {print $2}' <<< "$out"; }
        [ "$MODE" = use ] && [ "$(get far)" -gt 0 ] && { echo "FIRST USE: a run under the copy is past step 1,050"; exit 0; }
        [ "$MODE" = continue ] && [ "$(get continued)" -gt 0 ] && { echo "FIRST CONTINUE: a run is 100 steps past the save it continued from"; exit 0; }
        [ "$(get trouble)" -gt 0 ] && { echo "TROUBLE: a job log names a failed or missing copy, or a trainer that was killed or exited"; exit 0; }
        [ "$(get finished)" -ge 60 ] && { echo "ALL FINISHED on Run:ai"; exit 0; }
    else
        echo "$(date '+%F %H:%M') Run:ai not reached"
    fi
    [ $(( ($(date +%s) - began) / 3600 )) -ge "${MAXH:-12}" ] && { echo "stopped after ${MAXH:-12} hours"; exit 0; }
    sleep "${EVERY:-300}"
done
