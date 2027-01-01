#!/usr/bin/env bash
# For one more seed: wait until its training job has exported its codes, submit the checks' GPU job once, then hand over to
# wait_why.sh, which submits the CPU reading once and fetches the group results. Usage: go_why.sh SEED
set -uo pipefail
cd "$(dirname "$0")"
seed=${1:?seed}; R=/nfs/home/nglazman/crl-2/multiview-crl; D=out/burden_feasibility_20261102; A=$R/$D/adni/stage402; name=burden-why402-s$seed
r() { ssh -n -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "$@"; }
until r "test -f $A/DONE_s$seed"; do sleep 60; done
jobs=$(r "runai training standard list --project nglazman") || exit 1
if grep -q "$name " <<<"$jobs"; then echo "$(date) $name exists already"; else
    r "mkdir -p $A/why/s$seed && mkdir $A/why/s$seed/submission && (cd $R/$D/stage402/why && sha256sum -c --quiet why.sha256) && \
       runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --gpu-devices-request 1 --exclude-node dgxa100-c --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 80G --cpu-memory-limit 128G \
        --backoff-limit 6 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c 'cd $R && bash $D/stage402/why/job_collect.sh $seed'" || exit 1
    echo "$(date) submitted $name"
fi
sleep 30
exec ./wait_why.sh "$seed"
