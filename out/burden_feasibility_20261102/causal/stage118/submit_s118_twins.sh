#!/bin/bash
# Stage 118's twin job (rules in HANDOFF section 6, written 4 Dec about 00:30), with the user's go-ahead (the choices
# of about 00:05: "64 and 256 units, 3 seeds", each needing a twin built on an A100 first). It:
#   - checks, read-only, the six wide runs and exports, stage 112's adni_anchors.py (da8b2c4ebbc8) and the helper
#     modules it imports, no stage 118 twins yet, a working runai login and no job of this name;
#   - copies job_s118_twins.sh into the checkout's untracked stage118/ (checksum checked);
#   - submits one A100 job, burden-s118-twins.
# DRY=1 makes the checks and only prints the copy and submit commands.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=${JOB:-burden-s118-twins}
S=$D/causal/stage118
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
expect() { # REMOTE HASH12
    local there
    there=$(remote "sha256sum $1" | cut -c1-12)
    [ "$there" = "$2" ] || { echo "$1 is $there, not $2"; exit 1; }
    echo "$(basename "$1") is $2"
}
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
    echo "$(basename "$2") matches (${here:0:12})"
}

for w in 64 256; do
    folder=$([ "$w" = 64 ] && echo stage109/c64 || echo stage114/c256)
    for s in 42 1 2; do
        name=adni_codebatch_predict1_c${w}_20k_s$s
        remote "test -f $R/adni/runs/$name/report.json && test -f $R/adni/runs/$name/model.pt \
            && test -f $R/adni/$folder/exports/$name.npz" || { echo "$name: run or export missing"; exit 1; }
    done
done
echo "the six wide runs and their exports are on the cluster"
expect "$R/stage112/adni_anchors.py" da8b2c4ebbc8
expect "$R/warm.py" 69506dc92387  # commit 1bf7c96, on the cluster since 25 Nov: it trained every ADNI code and built
#                                     stage 112's twins (the PC's 27 Nov update never went to the cluster)
expect "$R/code_audit.py" c969414df558
remote "test ! -e $R/adni/stage118/floors" || { echo "stage 118's twins have already started on the cluster"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
if grep -q "$JOB " <<< "$jobs"; then
    echo "a job named $JOB already exists"
    exit 1
fi
echo "checks passed"

run remote "mkdir -p $R/stage118 $R/adni/logs"
run scp -q -o BatchMode=yes "$S/job_s118_twins.sh" "$HOST:$R/stage118/job_s118_twins.sh"
if [ "${DRY:-0}" != 1 ]; then same "$S/job_s118_twins.sh" "$R/stage118/job_s118_twins.sh"; fi
cmd="cd $REPO && bash $D/stage118/job_s118_twins.sh > $D/adni/logs/stage118_twins.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
