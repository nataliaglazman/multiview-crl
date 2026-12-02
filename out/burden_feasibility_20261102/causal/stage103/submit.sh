#!/bin/bash
# Stage 103 (rules in HANDOFF.md section 6, written before submission): one Run:ai A100 job continuing seed 4 from stage
# 93's control arm (job.sh). Run on the PC. Read-only checks first: the run name is new on both machines; runai can list
# jobs and burden-s103-s4 does not exist; the start model is on the cluster and matches the PC's copy; the cluster's
# stage93/warm.py is the PC's causal/stage93/warm.py. Then it copies job.sh to the cluster's untracked stage103/ folder
# (checksum checked) and submits. DRY=1 makes the checks and prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_plus40k_plus60k_plus60k
START=${P}_plus20k_lr1e-4_a100_s4
NAME=${P}_plus20k_lr1e-4_plus200k_a100_s4
JOB=burden-s103-s4
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
! ls "$D/runs" "$D/logs" | grep -q "$NAME" || { echo "$NAME already exists on the PC"; exit 1; }
remote "cd $R && ! ls runs logs | grep -q '$NAME'" || { echo "$NAME already exists on the cluster"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
! grep -q "$JOB" <<< "$jobs" || { echo "a job named $JOB already exists"; exit 1; }
here=$(sha256sum "$D/runs/$START/model.pt" | cut -c1-64)
there=$(remote "sha256sum $R/runs/$START/model.pt" | cut -c1-64)
[ "$here" = "$there" ] || { echo "the start model differs between the PC and the cluster"; exit 1; }
echo "start model: ${here:0:12}"
here=$(sha256sum "$D/causal/stage93/warm.py" | cut -c1-64)
there=$(remote "sha256sum $R/stage93/warm.py" | cut -c1-64)
[ "$here" = "$there" ] || { echo "the cluster's stage93/warm.py is not the PC's"; exit 1; }
echo "stage93/warm.py: ${here:0:12}"
run remote "mkdir -p $R/stage103"
run scp -q -o BatchMode=yes "$D/causal/stage103/job.sh" "$HOST:$R/stage103/job.sh"
if [ "${DRY:-0}" != 1 ]; then
    here=$(sha256sum "$D/causal/stage103/job.sh" | cut -c1-64)
    there=$(remote "sha256sum $R/stage103/job.sh" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "checksum differs for job.sh"; exit 1; }
    echo "copied job.sh (${here:0:12})"
fi
cmd="cd $REPO && bash $D/stage103/job.sh > $D/logs/stage103.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
