#!/bin/bash
# Stage 112b: copy the aggregate reports back once the job logs DONE. Each file is first checked on the cluster for
# anything shaped like an ADNI subject ID; nothing per subject leaves the cluster.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
remote "tail -n 1 $R/adni/logs/stage112b.log" | grep -q "stage 112b DONE" \
    || { echo "stage 112b has not logged DONE"; remote "tail -n 5 $R/adni/logs/stage112b.log" || true; exit 1; }
for f in score.json s112b.txt; do
    n=$(remote "grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage112b/$f || true")
    [ "$n" = 0 ] || { echo "$f holds $n lines shaped like a subject ID: not copied"; exit 1; }
    scp -q -o BatchMode=yes "$HOST:$R/adni/stage112b/$f" "$D/causal/stage112/b_$f"
    echo "copied $f"
done
