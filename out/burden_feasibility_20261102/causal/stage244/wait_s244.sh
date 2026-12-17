#!/bin/bash
# Watches stage 244's CPU job (burden-s244) from the PC every 5 minutes. When its log says DONE, copies back only
# score.json (per-code and per-width numbers) and the job log, each checked for a subject ID. Stops on FAILED, a
# traceback, a failed job or a job gone three polls in a row (Run:ai also says "not found" for a job just submitted).
# The job always exits 0, so a crash shows as FAILED in its log, not as a Run:ai retry. Writes its PID to wait.pid.
# The reading (read244.py, synthetic calibrations on the PC) is started by hand afterwards.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage244/run
mkdir -p "$S/logs"
echo $$ > "$S/wait.pid"
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=${JOB:-burden-s244}
LOG=stage244${JOB#burden-s244}.log
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
state_of() {
    local d s
    d=$(remote "runai training standard describe $1 --project nglazman 2>&1")
    s=$(grep -m1 -E "^Phase:" <<< "$d" | awk '{print $2}')
    [ -z "$s" ] && grep -qi "not found" <<< "$d" && s="not found"
    echo "${s:-?}"
}
gone=0
while true; do
    log=$(remote "tail -3 $R/logs/$LOG 2> /dev/null; grep -c Traceback $R/logs/$LOG 2> /dev/null")
    st=$(state_of $JOB)
    line="$(date +%H:%M) | $JOB $st: $(echo "$log" | tail -2 | head -1 | cut -c1-100)"
    if grep -q "stage 244 DONE" <<< "$log"; then
        echo "$line"
        for f in score.json; do
            scp -q -o BatchMode=yes "$HOST:$R/adni/stage244/$f" "${S:?}/$f.part" || { echo "copy of $f failed"; exit 1; }
            if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/$f.part"; then rm -f "${S:?}/$f.part"; echo "$f holds a subject ID"; exit 1; fi
            mv "$S/$f.part" "$S/$f"
        done
        if scp -q -o BatchMode=yes "$HOST:$R/logs/$LOG" "$S/logs/$LOG.part"; then
            if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/logs/$LOG.part"; then
                rm -f "${S:?}/logs/$LOG.part"; echo "$LOG holds a subject ID; not kept"
            else
                mv "$S/logs/$LOG.part" "$S/logs/$LOG"
            fi
        else
            echo "copy of $LOG failed"
        fi
        echo "$(date +%H:%M) copied back score.json and the log"; exit 0
    fi
    grep -q "stage 244 FAILED" <<< "$log" && { echo "$line"; echo "the scorer failed: $(grep FAILED <<< "$log")"; exit 1; }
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
