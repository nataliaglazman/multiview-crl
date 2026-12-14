#!/bin/bash
# Stage 157, step 1: waits (every 10 minutes, up to 12 hours) until burden-s157-bank1mm writes DONE on the cluster,
# checks check.json and the job's log for subject IDs, copies them into out/, and writes out/summary.txt (the replica
# of stage 130's 2 mm side, then rule R1). Stops early on a traceback or a failed step. The bank's own log names
# excluded subjects and is never copied. Stage 130's fetch.sh.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage157
HOST=${HOST:-aicheadnode}
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
O=$R/adni/stage157
LOG=$R/adni/logs/stage157a.log
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
for _ in $(seq 1 72); do
    remote "test -f $O/DONE" && break
    if remote "grep -qE 'Traceback|did not finish|differ from|holds a subject ID' $LOG $O/logs/check.log 2> /dev/null"; then
        echo "$(date +%H:%M) the job stopped:"
        remote "tail -8 $LOG; tail -15 $O/logs/check.log 2> /dev/null" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'
        exit 1
    fi
    phase=$(remote "runai training standard describe burden-s157-bank1mm --project nglazman 2> /dev/null \
        | awk '/^Phase:/{print \$2}'")
    last=$(remote "tail -1 $LOG 2> /dev/null | cut -c1-100" | grep -vE '[0-9]{3}_S_[0-9]{3,5}')
    echo "$(date +%H:%M) waiting; phase ${phase:-?}; ${last:-no output yet}"
    sleep 600
done
remote "test -f $O/DONE" || { echo "$(date +%H:%M) not done after 12 hours"; exit 1; }
for f in "$O/check.json" "$LOG"; do
    if remote "grep -qE '[0-9]{3}_S_[0-9]{3,5}' $f"; then echo "$f holds a subject ID; nothing copied"; exit 1; fi
done
mkdir -p "$S/out"
scp -q -o BatchMode=yes "$HOST:$O/check.json" "$S/out/" || { echo "the copy failed"; exit 1; }
scp -q -o BatchMode=yes "$HOST:$LOG" "$S/out/job.log" 2> /dev/null
"$PY" "$S/summary.py" "$S/out/check.json" --stage130 "$D/causal/stage130/out/check.json" --json "$S/out/rules.json" \
    | tee "$S/out/summary.txt"
echo "$(date +%H:%M) done"
