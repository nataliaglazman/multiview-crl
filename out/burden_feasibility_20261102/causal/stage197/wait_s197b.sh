#!/bin/bash
# Watches stage 197's job after amendment A3 (burden-s197b) from the PC every 5 minutes. When the log says DONE, copies back only
# score.json, rules.txt and the log, each checked for a subject ID; stops on a traceback, a failed check or a failed job.
# Writes its PID to wait.pid.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage197
echo $$ > "$S/wait.pid"
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
mkdir -p "$S/logs"
gone=0
while true; do
    log=$(remote "tail -3 $R/logs/stage197b.log 2> /dev/null; grep -c Traceback $R/logs/stage197b.log 2> /dev/null")
    desc=$(remote "runai training standard describe burden-s197b --project nglazman 2>&1")
    state=$(grep -m1 -E "^Phase:" <<< "$desc" | awk '{print $2}')
    [ -z "$state" ] && grep -qi "not found" <<< "$desc" && state="not found"
    echo "$(date +%H:%M) job ${state:-?} | $(echo "$log" | tail -2 | head -1 | cut -c1-140)"
    if grep -q "stage 197 DONE" <<< "$log"; then
        for f in score.json rules.txt; do
            scp -q -o BatchMode=yes "$HOST:$R/adni/stage197b/$f" "$S/$f.part" || { echo "copy of $f failed"; exit 1; }
            if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/$f.part"; then rm -f "$S/$f.part"; echo "$f holds a subject ID"; exit 1; fi
            mv "$S/$f.part" "$S/$f"
        done
        scp -q -o BatchMode=yes "$HOST:$R/logs/stage197b.log" "$S/logs/stage197b.log.part"
        if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/logs/stage197b.log.part"; then
            rm -f "$S/logs/stage197b.log.part"; echo "the log holds a subject ID; not kept"
        else
            mv "$S/logs/stage197b.log.part" "$S/logs/stage197b.log"
        fi
        echo "$(date +%H:%M) copied back score.json, rules.txt and the log"; exit 0
    fi
    if [ "$(tail -1 <<< "$log")" != 0 ] && [ -n "$(tail -1 <<< "$log")" ]; then echo "traceback in the job log"; exit 1; fi
    if grep -qiE "stage 197 stops|FAILED|do not run here|holds a subject ID" <<< "$log"; then
        echo "the job stopped on a check"; exit 1
    fi
    [ "${state,,}" = failed ] && { echo "job failed"; exit 1; }
    if [ "${state,,}" = "not found" ]; then gone=$((gone + 1)); [ $gone -ge 3 ] && { echo "job gone"; exit 1; }; else gone=0; fi
    sleep 300
done
