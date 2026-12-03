#!/bin/bash
# Print submission commands for the cluster submit host, without connecting or submitting.
set -euo pipefail
repo=/nfs/home/nglazman/crl-2/multiview-crl
scripts=out/burden_feasibility_20261102/stage114_followup
submit() {
    local name=$1 script=$2
    shift 2
    printf 'runai training standard submit %s --project nglazman ' "$name"
    printf '%s ' --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c
    printf "'cd %s && bash %s/%s %s'\n" "$repo" "$scripts" "$script" "$*"
}
for seed in 201 202 203 204 205; do
    for width in 128 256; do
        submit "burden-s114r-c${width}-s${seed}" job_width.sh "$width" "$seed"
    done
done
for seed in 42 1 2; do
    submit "burden-s114-chart-s${seed}" job_charts.sh "$seed"
done
