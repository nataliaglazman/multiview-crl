#!/bin/bash
# Stage 125: waits (every 5 minutes, up to 4 hours) until burden-s125-nuisance writes DONE on the cluster, checks
# audit.json for subject IDs, copies it and the job's logs into out/, and writes out/summary.txt (rules N and S).
# Stops early on a traceback.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage125
HOST=${HOST:-aicheadnode}
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
O=$R/adni/stage125
LOG=$R/adni/logs/stage125.log
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
for _ in $(seq 1 48); do
    remote "test -f $O/DONE" && break
    if remote "grep -q Traceback $LOG $O/logs/audit.log 2> /dev/null"; then
        echo "$(date +%H:%M) the job raised:"
        remote "tail -25 $O/logs/audit.log $LOG 2> /dev/null"
        exit 1
    fi
    phase=$(remote "runai training standard describe burden-s125-nuisance --project nglazman 2> /dev/null \
        | awk '/^Phase:/{print \$2}'")
    last=$(remote "tail -1 $O/logs/audit.log 2> /dev/null | cut -c1-100")
    echo "$(date +%H:%M) waiting; phase ${phase:-?}; ${last:-no output yet}"
    sleep 300
done
remote "test -f $O/DONE" || { echo "$(date +%H:%M) not done after 4 hours"; exit 1; }
if remote "grep -qE '[0-9]{3}_S_[0-9]{4}' $O/audit.json"; then echo "audit.json holds a subject ID; not copied"; exit 1; fi
mkdir -p "$S/out"
scp -q -o BatchMode=yes "$HOST:$O/audit.json" "$S/out/" || { echo "the copy failed"; exit 1; }
scp -q -o BatchMode=yes "$HOST:$LOG" "$S/out/job.log" 2> /dev/null
scp -q -o BatchMode=yes "$HOST:$O/logs/audit.log" "$S/out/audit.log" 2> /dev/null
"$PY" "$S/summary.py" "$S/out/audit.json" | tee "$S/out/summary.txt"
echo "$(date +%H:%M) done"
