#!/bin/bash
# Watches stage 255 (burden-s255) from the PC every 5 minutes. When the log says DONE, copies back only score.json,
# rules.txt and the logs, each checked for a subject ID, into causal/stage255/run/, and reads the rules again on the
# PC. Stops on FAILED, a traceback, a failed job or a job gone three polls in a row. The job always exits 0, so a
# crash shows as FAILED in the log, not as a Run:ai retry. Writes its PID to run/wait.pid.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage255/run
mkdir -p "$S/logs"
echo $$ > "$S/wait.pid"
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
fetch() {  # fetch REMOTE LOCAL: copies one file back unless it holds a subject ID
    scp -q -o BatchMode=yes "$HOST:$1" "$2.part" || { echo "copy of $1 failed"; return 1; }
    if grep -aqE '[0-9]{3}_S_[0-9]{3,5}' "$2.part"; then rm -f "$2.part"; echo "$1 holds a subject ID; not kept"; return 1; fi
    mv "$2.part" "$2"
}
gone=0
while true; do
    log=$(remote "tail -3 $R/logs/stage255.log 2> /dev/null; grep -c Traceback $R/logs/stage255.log $R/adni/stage255/logs/score.log 2> /dev/null | awk -F: '{s += \$NF} END {print s + 0}'")
    desc=$(remote "runai training standard describe burden-s255 --project nglazman 2>&1")
    state=$(grep -m1 -E "^Phase:" <<< "$desc" | awk '{print $2}')
    [ -z "$state" ] && grep -qi "not found" <<< "$desc" && state="not found"
    echo "$(date +%H:%M) job ${state:-?} | $(echo "$log" | tail -2 | head -1 | grep -vE '[0-9]{3}_S_[0-9]{3,5}' | cut -c1-140)"
    if grep -q "stage 255 DONE" <<< "$log"; then
        fetch "$R/adni/stage255/score.json" "$S/score.json" || exit 1
        fetch "$R/adni/stage255/rules.txt" "$S/rules.txt" || exit 1
        fetch "$R/logs/stage255.log" "$S/logs/stage255.log" || true
        fetch "$R/adni/stage255/logs/score.log" "$S/logs/score.log" || true
        echo "$(date +%H:%M) copied back score.json, rules.txt and the logs"
        PYTHONPATH=$D/causal/stage255:$D/causal/stage240:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. \
            "$PY" "$D/causal/stage255/score255.py" rules "$S/score.json" --summary "$S/rules_pc.txt" > /dev/null \
            && cmp -s "$S/rules.txt" "$S/rules_pc.txt" && echo "the PC's reading equals the job's" \
            || echo "the PC's reading differs from the job's: compare run/rules.txt and run/rules_pc.txt"
        exit 0
    fi
    grep -q "stage 255 FAILED" <<< "$log" && { echo "the job failed: $(grep 'FAILED' <<< "$log")"; exit 1; }
    if [ "$(tail -1 <<< "$log")" != 0 ] && [ -n "$(tail -1 <<< "$log")" ]; then echo "traceback in the job's logs"; exit 1; fi
    [ "${state,,}" = failed ] && { echo "job failed"; exit 1; }
    if [ "${state,,}" = "not found" ]; then gone=$((gone + 1)); [ $gone -ge 3 ] && { echo "job gone"; exit 1; }; else gone=0; fi
    sleep 300
done
