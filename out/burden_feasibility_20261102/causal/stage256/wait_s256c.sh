#!/bin/bash
# Watches stage 256's width control (burden-s256-c, a CPU job) from the PC every 5 minutes. When its log says DONE, copies
# back only width/score.json, width/rules.txt and the job log, each checked for a subject ID. Stops on FAILED, a
# traceback, a failed job or a job gone three polls in a row (Run:ai's describe says "not found" for new jobs too). The
# job always exits 0, so a crash shows as FAILED in its log, not as a Run:ai retry. Writes its PID to run_c/wait.pid.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage256/run_c
mkdir -p "$S/logs"
echo $$ > "$S/wait.pid"
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s256-c
LOG=$R/logs/stage256_width.log
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
state_of() {
    local d s
    d=$(remote "runai training standard describe $JOB --project nglazman 2>&1")
    s=$(grep -m1 -E "^Phase:" <<< "$d" | awk '{print $2}')
    [ -z "$s" ] && grep -qi "not found" <<< "$d" && s="not found"
    echo "${s:-?}"
}
gone=0
while true; do
    log=$(remote "tail -3 $LOG 2> /dev/null; grep -c Traceback $LOG 2> /dev/null")
    st=$(state_of)
    line="$(date +%H:%M) | $JOB $st: $(echo "$log" | tail -2 | head -1 | cut -c1-110)"
    if grep -q "stage 256 width control DONE" <<< "$log"; then
        echo "$line"
        for f in score.json rules.txt; do
            scp -q -o BatchMode=yes "$HOST:$R/adni/stage256/width/$f" "${S:?}/$f.part" || { echo "copy of $f failed"; exit 1; }
            if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/$f.part"; then rm -f "${S:?}/$f.part"; echo "$f holds a subject ID"; exit 1; fi
            mv "$S/$f.part" "$S/$f"
        done
        scp -q -o BatchMode=yes "$HOST:$LOG" "$S/logs/stage256_width.log.part" || { echo "copy of the log failed"; exit 1; }
        if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/logs/stage256_width.log.part"; then
            rm -f "${S:?}/logs/stage256_width.log.part"; echo "the log holds a subject ID; not kept"
        else
            mv "$S/logs/stage256_width.log.part" "$S/logs/stage256_width.log"
        fi
        echo "$(date +%H:%M) copied back score.json, rules.txt and the log"; exit 0
    fi
    grep -q "stage 256 width control FAILED" <<< "$log" && { echo "$line"; echo "the width control failed: $(grep FAILED <<< "$log")"; exit 1; }
    if [ "$(tail -1 <<< "$log")" != 0 ] && [ -n "$(tail -1 <<< "$log")" ]; then echo "$line"; echo "traceback in the log"; exit 1; fi
    [ "${st,,}" = failed ] && { echo "$line"; echo "$JOB failed"; exit 1; }
    if [ "${st,,}" = "not found" ] && ! grep -q "DONE" <<< "$log"; then
        gone=$((gone + 1))
        [ "$gone" -ge 3 ] && { echo "$line"; echo "$JOB gone"; exit 1; }
    else
        gone=0
    fi
    echo "$line"
    sleep 300
done
