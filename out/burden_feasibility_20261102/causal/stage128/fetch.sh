#!/bin/bash
# Stage 128: waits (every 5 minutes, up to 4 hours) until burden-s128-protocol writes DONE on the cluster, checks
# score.json for subject IDs, copies it and the job's logs into out/, and writes out/summary.txt (the rules). Stops
# early on a traceback.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage128
HOST=${HOST:-aicheadnode}
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
O=$R/adni/stage128
LOG=$R/adni/logs/stage128.log
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
for _ in $(seq 1 48); do
    remote "test -f $O/DONE" && break
    if remote "grep -q Traceback $LOG $O/logs/score.log 2> /dev/null"; then
        echo "$(date +%H:%M) the job raised:"
        remote "tail -25 $O/logs/score.log $LOG 2> /dev/null"
        exit 1
    fi
    phase=$(remote "runai training standard describe burden-s128-protocol --project nglazman 2> /dev/null \
        | awk '/^Phase:/{print \$2}'")
    last=$(remote "tail -1 $O/logs/score.log 2> /dev/null | cut -c1-100")
    echo "$(date +%H:%M) waiting; phase ${phase:-?}; ${last:-no output yet}"
    sleep 300
done
remote "test -f $O/DONE" || { echo "$(date +%H:%M) not done after 4 hours"; exit 1; }
if remote "grep -qE '[0-9]{3}_S_[0-9]{4}' $O/score.json"; then echo "score.json holds a subject ID; not copied"; exit 1; fi
mkdir -p "$S/out"
scp -q -o BatchMode=yes "$HOST:$O/score.json" "$S/out/" || { echo "the copy failed"; exit 1; }
scp -q -o BatchMode=yes "$HOST:$LOG" "$S/out/job.log" 2> /dev/null
scp -q -o BatchMode=yes "$HOST:$O/logs/score.log" "$S/out/score.log" 2> /dev/null
"$PY" "$S/summary.py" "$S/out/score.json" | tee "$S/out/summary.txt"
echo "$(date +%H:%M) done"
