#!/bin/bash
# Watches stage 199's run 3 (Slurm job on CREATE, id in run3/job.id) from the PC every 5 minutes. When the log says
# DONE, copies back only score.json, rules.txt and the log, each checked for a subject ID, into causal/stage199/run3/.
# Stops on FAILED, a traceback, the job leaving the queue without DONE (three polls in a row), or CREATE unreachable for
# six polls in a row (its login may need a new multi-factor approval). Writes its PID to run3/wait.pid.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage199/run3
echo $$ > "$S/wait.pid"
HOST=create
R=/scratch/users/k24058220/crl199/$D
JOB=$(cat "$S/job.id")
remote() { timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@" 2> /dev/null; }
mkdir -p "$S/logs"
gone=0
lost=0
while true; do
    out=$(remote "echo OK; squeue -h -j $JOB -o %T 2> /dev/null; echo '--'; tail -3 $R/logs/stage199c.log 2> /dev/null; grep -c Traceback $R/logs/stage199c.log 2> /dev/null")
    if ! grep -q "^OK" <<< "$out"; then
        lost=$((lost + 1)); echo "$(date +%H:%M) CREATE not reachable ($lost)"
        [ $lost -ge 6 ] && { echo "CREATE unreachable for 30 minutes (multi-factor approval?)"; exit 1; }
        sleep 300; continue
    fi
    lost=0
    state=$(sed -n '2p' <<< "$out"); [ "$state" = "--" ] && state=""
    log=$(sed -n '/^--$/,$p' <<< "$out" | tail -n +2)
    echo "$(date +%H:%M) job ${state:-not in queue} | $(echo "$log" | tail -2 | head -1 | cut -c1-140)"
    if grep -q "stage 199 run 3 DONE" <<< "$log"; then
        for f in score.json rules.txt; do
            timeout 300 scp -q -o BatchMode=yes "$HOST:$R/adni/stage199c/$f" "${S:?}/$f.part" 2> /dev/null || { echo "copy of $f failed"; exit 1; }
            if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/$f.part"; then rm -f "${S:?}/$f.part"; echo "$f holds a subject ID"; exit 1; fi
            mv "$S/$f.part" "$S/$f"
        done
        timeout 300 scp -q -o BatchMode=yes "$HOST:$R/logs/stage199c.log" "$S/logs/stage199c.log.part" 2> /dev/null
        if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/logs/stage199c.log.part"; then
            rm -f "${S:?}/logs/stage199c.log.part"; echo "the log holds a subject ID; not kept"
        else
            mv "$S/logs/stage199c.log.part" "$S/logs/stage199c.log"
        fi
        echo "$(date +%H:%M) copied back score.json, rules.txt and the log"; exit 0
    fi
    grep -q "stage 199 run 3 FAILED" <<< "$log" && { echo "the job failed: $(grep 'FAILED' <<< "$log")"; exit 1; }
    if [ "$(tail -1 <<< "$log")" != 0 ] && [ -n "$(tail -1 <<< "$log")" ]; then echo "traceback in the job log"; exit 1; fi
    if [ -z "$state" ]; then gone=$((gone + 1)); [ $gone -ge 3 ] && { echo "job left the queue without DONE"; exit 1; }; else gone=0; fi
    sleep 300
done
