#!/bin/bash
# Watches stage 190's job (burden-s190b, amendment A1) from the PC every 10 minutes. When the log says DONE, copies back only
# score.json, rules.txt and the log, each checked for a subject ID; stops on a traceback or a failed job. Writes its PID
# to wait.pid.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage190
echo $$ > "$S/wait.pid"
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
mkdir -p "$S/logs"
gone=0
while true; do
    log=$(remote "tail -3 $R/logs/stage190b.log 2> /dev/null; grep -c Traceback $R/logs/stage190b.log 2> /dev/null")
    desc=$(remote "runai training standard describe burden-s190b --project nglazman 2>&1")
    state=$(grep -m1 -E "^Phase:" <<< "$desc" | awk '{print $2}')
    [ -z "$state" ] && grep -qi "not found" <<< "$desc" && state="not found"
    echo "$(date +%H:%M) job ${state:-?} | $(echo "$log" | tail -2 | head -1 | cut -c1-140)"
    if grep -q "stage 190 DONE" <<< "$log"; then
        for f in score.json rules.txt; do
            scp -q -o BatchMode=yes "$HOST:$R/adni/stage190/$f" "$S/$f.part" || { echo "copy of $f failed"; exit 1; }
            if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/$f.part"; then rm -f "$S/$f.part"; echo "$f holds a subject ID"; exit 1; fi
            mv "$S/$f.part" "$S/$f"
        done
        scp -q -o BatchMode=yes "$HOST:$R/logs/stage190b.log" "$S/logs/stage190b.log.part"
        if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/logs/stage190b.log.part"; then
            rm -f "$S/logs/stage190b.log.part"; echo "the log holds a subject ID; not kept"
        else
            mv "$S/logs/stage190b.log.part" "$S/logs/stage190b.log"
        fi
        echo "$(date +%H:%M) copied back score.json, rules.txt and the log"; exit 0
    fi
    if [ "$(tail -1 <<< "$log")" != 0 ] && [ -n "$(tail -1 <<< "$log")" ]; then echo "traceback in the job log"; exit 1; fi
    if grep -qiE "alignment fails|could not be rebuilt|does not recompute|do not hold the same|holds a subject ID|not hold 8 times|different input grids|boxes of one size|would wrap around" <<< "$log"; then
        echo "the job stopped on a check"; exit 1
    fi
    [ "${state,,}" = failed ] && { echo "job failed"; exit 1; }
    if [ "${state,,}" = "not found" ]; then gone=$((gone + 1)); [ $gone -ge 3 ] && { echo "job gone"; exit 1; }; else gone=0; fi
    sleep 600
done
