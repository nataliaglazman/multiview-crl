#!/bin/bash
# Watches one of stage 257's Run:ai jobs (burden-s257-a, -net or -b) from the PC every 5 minutes. When its log says
# DONE, copies back only that part's score_*.json, rules_*.txt and the job log, each checked for a subject ID (the
# network part: its log and components257.json, which holds sizes and checksums and nothing per person). Stops on
# FAILED, a traceback, a failed job or a job gone three polls in a row (Run:ai says "not found" for a job just submitted
# too). The job always exits 0, so a crash shows as FAILED in its log, not as a Run:ai retry.
#   bash wait_s257.sh a|net|b      (PID in run/wait_<part>.pid)
PART=${1:?a, net or b}
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage257/run
mkdir -p "$S/logs"
echo $$ > "$S/wait_$PART.pid"
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s257-$PART
LOG=stage257-$PART.log
case "$PART" in
a) files="score_codes.json score_fine.json rules_a.txt" ;;
net) files="components/components257.json" ;;
b) files="score_nets.json rules_b.txt" ;;
*) echo "no part $PART"; exit 1 ;;
esac
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
state_of() {
    local d s
    d=$(remote "runai training standard describe $JOB --project nglazman 2>&1")
    s=$(grep -m1 -E "^Phase:" <<< "$d" | awk '{print $2}')
    [ -z "$s" ] && grep -qi "not found" <<< "$d" && s="not found"
    echo "${s:-?}"
}
fetch() {  # fetch REMOTE LOCAL: copied only if it holds no subject ID
    scp -q -o BatchMode=yes "$HOST:$1" "$2.part" || { echo "copy of $1 failed"; return 1; }
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$2.part"; then rm -f "$2.part"; echo "$1 holds a subject ID; not kept"; return 1; fi
    mv "$2.part" "$2"
}
gone=0
while true; do
    log=$(remote "tail -3 $R/logs/$LOG 2> /dev/null; grep -c Traceback $R/logs/$LOG 2> /dev/null")
    st=$(state_of)
    line="$(date +%H:%M) | $JOB $st: $(echo "$log" | tail -2 | head -1 | cut -c1-110)"
    if grep -q "stage 257 $PART DONE" <<< "$log"; then
        echo "$line"
        for f in $files; do fetch "$R/adni/stage257/$f" "$S/$(basename "$f")" || exit 1; done
        fetch "$R/logs/$LOG" "$S/logs/$LOG" || true
        echo "$(date +%H:%M) copied back: $files and the log"; exit 0
    fi
    grep -q "stage 257 $PART FAILED" <<< "$log" && { echo "$line"; echo "failed: $(grep FAILED <<< "$log")"; exit 1; }
    if [ "$(tail -1 <<< "$log")" != 0 ] && [ -n "$(tail -1 <<< "$log")" ]; then echo "$line"; echo "traceback in the log"; exit 1; fi
    [ "${st,,}" = failed ] && { echo "$line"; echo "$JOB failed"; exit 1; }
    if [ "${st,,}" = "not found" ]; then
        gone=$((gone + 1))
        [ "$gone" -ge 3 ] && { echo "$line"; echo "$JOB gone"; exit 1; }
    else
        gone=0
    fi
    echo "$line"
    sleep 300
done
