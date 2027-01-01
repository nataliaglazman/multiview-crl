#!/bin/bash
# Stage 313: puts P1's waiting jobs (seeds given) back in the queue with the A100 nodes allowed too. The V100s were full at
# 12:33. Only a job that has not started and has no run folder is touched. The same job script, checksums and flags as in
# submit_rebuild.sh; only the list of allowed nodes changes. Usage: requeue_rebuild.sh SEED [SEED ...]
set -euo pipefail
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
D=out/burden_feasibility_20261102
S=$(cd "$(dirname "$0")" && pwd)
EXCLUDE="--exclude-node dgxa100-a --exclude-node h1 --exclude-node h2 --exclude-node h3"
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
for f in job_rebuild.sh warm.py stop313.py; do
    [ "$(sha256sum "$S/$f" | cut -c1-64)" = "$(remote "sha256sum $REPO/$D/stage313/$f" | cut -c1-64)" ] || { echo "$f differs"; exit 1; }
done
for s in "$@"; do
    job=burden-s313-p1-s$s
    run=adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s$s
    state=$(remote "test -e $REPO/$D/adni/runs/$run && echo has-run; test -e $REPO/$D/adni/logs/stage313_P1_s$s.log && echo has-log; runai training standard describe $job 2>&1 | grep -E '^ $job.*Pending' | head -1")
    if grep -qE 'has-run|has-log' <<< "$state" || ! grep -q Pending <<< "$state"; then echo "$job has started, left alone"; continue; fi
    remote "runai training standard delete $job" 2>&1 | tail -1
    for _ in 1 2 3 4 5 6; do remote "runai training standard list --project nglazman 2>&1 | grep -q $job" || break; sleep 5; done
    cmd="cd $REPO && bash $D/stage313/job_rebuild.sh $s >> $D/adni/logs/stage313_P1_s$s.log 2>&1"
    remote "runai training standard submit $job --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\"" 2>&1 | head -1
done
echo "$(date '+%F %T') requeued: $*"
