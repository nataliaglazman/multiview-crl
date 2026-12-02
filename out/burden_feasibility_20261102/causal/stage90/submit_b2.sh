#!/bin/bash
# Stage 90 B' (rule change in HANDOFF section 6), run on the PC with the user's OK (given 30 Nov: re-read first).
# Read-only checks on the cluster (B's exports exist, no b2 output, no job of this name), then it copies job_b2.sh and the
# PC's adni_width.py (now with --agree-on unseen) into the checkout's untracked stage90/ folder (checksums checked) and
# submits one A100 job, burden-s90-b2 (charts and scores on B's exports, no training). DRY=1 prints the copy and submit.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s90-b2
FILES="adni_width.py causal/stage90/job_b2.sh"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
for run in adni_predict1_c24_20k adni_predict1_c24_20k_s1; do
    remote "test -f $R/adni/stage90/exports/$run.npz" || { echo "$run: no export on the cluster"; exit 1; }
done
remote "test -f $R/stage90/chart_check.py && test -f $R/stage90/panel_check.py && test -f $R/stage90/pool_check.py" \
    || { echo "B's copied scripts are missing from $R/stage90"; exit 1; }
remote "test ! -e $R/adni/stage90/b2" || { echo "$R/adni/stage90/b2 already exists"; exit 1; }
if remote "runai training standard list --project nglazman 2> /dev/null | grep -q '$JOB'"; then
    echo "a job named $JOB already exists"
    exit 1
fi
for f in $FILES; do
    run scp -q -o BatchMode=yes "$D/$f" "$HOST:$R/stage90/$(basename "$f")"
    if [ "${DRY:-0}" != 1 ]; then
        here=$(sha256sum "$D/$f" | cut -c1-64)
        there=$(remote "sha256sum $R/stage90/$(basename "$f")" | cut -c1-64)
        [ "$here" = "$there" ] || { echo "checksum differs for $f"; exit 1; }
        echo "copied $f (${here:0:12})"
    fi
done
cmd="cd $REPO && bash $D/stage90/job_b2.sh > $D/adni/logs/stage90_b2.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
