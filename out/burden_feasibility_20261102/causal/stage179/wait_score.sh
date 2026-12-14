#!/bin/bash
# Watches stage 179's scoring job (burden-s179-score) from the PC every 10 minutes. When the log says DONE, copies back
# only score.json, rules.txt and the log, each checked for a subject ID; stops on a traceback or a failed job.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage179
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
gone=0
while true; do
    log=$(remote "tail -3 $R/logs/stage179_score.log 2> /dev/null; grep -c Traceback $R/logs/stage179_score.log 2> /dev/null")
    state=$(remote "runai training standard describe burden-s179-score --project nglazman 2>&1" | grep -m1 -oiE "succeeded|failed|running|pending|not found")
    echo "$(date +%H:%M) job ${state:-?} | $(echo "$log" | tail -2 | head -1 | cut -c1-120)"
    if grep -q "scoring DONE" <<< "$log"; then
        for f in score.json rules.txt; do
            scp -q -o BatchMode=yes "$HOST:$R/adni/stage179/$f" "$S/$f.part" || { echo "copy of $f failed"; exit 1; }
            if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/$f.part"; then rm -f "$S/$f.part"; echo "$f holds a subject ID"; exit 1; fi
            mv "$S/$f.part" "$S/$f"
        done
        scp -q -o BatchMode=yes "$HOST:$R/logs/stage179_score.log" "$S/logs/stage179_score.log"
        echo "$(date +%H:%M) copied back score.json, rules.txt and the log"; exit 0
    fi
    if [ "$(tail -1 <<< "$log")" != 0 ] && [ -n "$(tail -1 <<< "$log")" ]; then echo "traceback in the scoring log"; exit 1; fi
    [ "${state,,}" = failed ] && { echo "job failed"; exit 1; }
    if [ "${state,,}" = "not found" ]; then gone=$((gone + 1)); [ $gone -ge 3 ] && { echo "job gone"; exit 1; }; else gone=0; fi
    sleep 600
done
