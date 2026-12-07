#!/bin/bash
# Waits (every 5 minutes, up to 4 hours) until burden-ae14-images writes DONE on the cluster, checks summary.json for
# subject IDs, copies images.npz and summary.json (three held-out subjects' slices, no IDs; the user allowed them
# back on 4 Dec) and the job's log into out/, and draws the figures with plot.py. Stops early on a traceback.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage115b_autoencoder_images
HOST=${HOST:-aicheadnode}
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
O=$R/adni/stage115b_autoencoder_images
LOG=$R/adni/logs/ae14_images.log
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
for _ in $(seq 1 48); do
    remote "test -f $O/DONE" && break
    if remote "grep -q Traceback $LOG 2> /dev/null"; then
        echo "$(date +%H:%M) the job raised:"
        remote "tail -20 $LOG"
        exit 1
    fi
    phase=$(remote "runai training standard describe burden-ae14-images --project nglazman 2> /dev/null \
        | awk '/^Phase:/{print \$2}'")
    echo "$(date +%H:%M) waiting; phase ${phase:-?}"
    sleep 300
done
remote "test -f $O/DONE" || { echo "$(date +%H:%M) not done after 4 hours"; exit 1; }
if remote "grep -qE '[0-9]{3}_S_[0-9]{4}' $O/summary.json"; then echo "summary.json holds a subject ID; not copied"; exit 1; fi
mkdir -p "$S/out"
scp -q -o BatchMode=yes "$HOST:$O/images.npz" "$HOST:$O/summary.json" "$S/out/" || { echo "the copy failed"; exit 1; }
scp -q -o BatchMode=yes "$HOST:$LOG" "$S/out/job.log" 2> /dev/null
"$PY" "$S/plot.py" "$S/out"
echo "$(date +%H:%M) done"
