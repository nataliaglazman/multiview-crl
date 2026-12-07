#!/bin/bash
# Stage 120: waits (every 10 minutes, up to 6 hours) until burden-s120-ae64 writes DONE on the cluster, checks each
# text file for subject IDs, copies graphs.csv, training.json, the figure's summary.json and images.npz (three held-out
# subjects' slices, no IDs; the user allowed them back on 4 Dec) and the job's log into out/, then writes summary.txt
# (the rules) and draws out/images/ae64_{axial,coronal,sagittal}.png. Stops early on a traceback.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage120
HOST=${HOST:-aicheadnode}
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
O=$R/adni/stage120
LOG=$R/adni/logs/stage120.log
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
for _ in $(seq 1 36); do
    remote "test -f $O/DONE" && break
    if remote "grep -q Traceback $LOG 2> /dev/null"; then
        echo "$(date +%H:%M) the job raised:"
        remote "tail -25 $LOG"
        exit 1
    fi
    phase=$(remote "runai training standard describe burden-s120-ae64 --project nglazman 2> /dev/null \
        | awk '/^Phase:/{print \$2}'")
    last=$(remote "grep -E '^(t1|flair) |compare|figure' $LOG 2> /dev/null | tail -1 | cut -c1-120")
    echo "$(date +%H:%M) waiting; phase ${phase:-?}; ${last:-no output yet}"
    sleep 600
done
remote "test -f $O/DONE" || { echo "$(date +%H:%M) not done after 6 hours"; exit 1; }
for f in graphs.csv training.json images/summary.json; do
    if remote "grep -qE '[0-9]{3}_S_[0-9]{4}' $O/$f"; then echo "$f holds a subject ID; nothing copied"; exit 1; fi
done
mkdir -p "$S/out/images"
scp -q -o BatchMode=yes "$HOST:$O/graphs.csv" "$HOST:$O/training.json" "$S/out/" || { echo "the copy failed"; exit 1; }
scp -q -o BatchMode=yes "$HOST:$O/images/summary.json" "$HOST:$O/images/images.npz" "$S/out/images/" \
    || { echo "the figure's copy failed"; exit 1; }
scp -q -o BatchMode=yes "$HOST:$LOG" "$S/out/job.log" 2> /dev/null
"$PY" "$S/summary.py" "$S/out" | tee "$S/out/summary.txt"
"$PY" "$D/causal/stage115b_autoencoder_images/plot.py" "$S/out/images" --prefix ae64
echo "$(date +%H:%M) done"
