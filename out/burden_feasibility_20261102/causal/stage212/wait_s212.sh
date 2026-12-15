#!/bin/bash
# Watches stage 212 (burden-s212) from the PC every 5 minutes. When the log says DONE, copies back only score.json,
# rules.txt, parcels212.npz (one label per voxel; an aggregate) and the log, each checked for a subject ID. Stops on
# FAILED, a traceback, a failed job or a job gone three polls in a row. The job always exits 0, so a crash shows as FAILED
# in the log, not as a Run:ai retry. Writes its PID to wait.pid.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage212/run
echo $$ > "$S/wait.pid"
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
mkdir -p "$S/logs"
gone=0
while true; do
    log=$(remote "tail -3 $R/logs/stage212.log 2> /dev/null; grep -c Traceback $R/logs/stage212.log 2> /dev/null")
    desc=$(remote "runai training standard describe burden-s212 --project nglazman 2>&1")
    state=$(grep -m1 -E "^Phase:" <<< "$desc" | awk '{print $2}')
    [ -z "$state" ] && grep -qi "not found" <<< "$desc" && state="not found"
    echo "$(date +%H:%M) job ${state:-?} | $(echo "$log" | tail -2 | head -1 | cut -c1-140)"
    if grep -q "stage 212 DONE" <<< "$log"; then
        for f in score.json rules.txt parcels212.npz; do
            scp -q -o BatchMode=yes "$HOST:$R/adni/stage212/$f" "${S:?}/$f.part" || { echo "copy of $f failed"; exit 1; }
            if grep -aqE '[0-9]{3}_S_[0-9]{3,5}' "$S/$f.part"; then rm -f "${S:?}/$f.part"; echo "$f holds a subject ID"; exit 1; fi
            mv "$S/$f.part" "$S/$f"
        done
        scp -q -o BatchMode=yes "$HOST:$R/logs/stage212.log" "$S/logs/stage212.log.part"
        if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/logs/stage212.log.part"; then
            rm -f "${S:?}/logs/stage212.log.part"; echo "the log holds a subject ID; not kept"
        else
            mv "$S/logs/stage212.log.part" "$S/logs/stage212.log"
        fi
        echo "$(date +%H:%M) copied back score.json, rules.txt, parcels212.npz and the log"; exit 0
    fi
    grep -q "stage 212 FAILED" <<< "$log" && { echo "the job failed: $(grep 'FAILED' <<< "$log")"; exit 1; }
    if [ "$(tail -1 <<< "$log")" != 0 ] && [ -n "$(tail -1 <<< "$log")" ]; then echo "traceback in the job log"; exit 1; fi
    [ "${state,,}" = failed ] && { echo "job failed"; exit 1; }
    if [ "${state,,}" = "not found" ]; then gone=$((gone + 1)); [ $gone -ge 3 ] && { echo "job gone"; exit 1; }; else gone=0; fi
    sleep 300
done
