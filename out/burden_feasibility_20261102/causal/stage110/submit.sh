#!/bin/bash
# Stage 110 (rules in HANDOFF section 6, written before submission): plain InfoNCE at 8 units, seeds 6-15, as two
# Run:ai A100 jobs of five (burden-s110-a: 6-10, burden-s110-b: 11-15). Run on the PC only with the user's OK for
# Run:ai. Read-only checks first:
#   - the run names are new on both machines;
#   - runai can list jobs (the login is current) and neither job name exists;
#   - the cluster's tracked warm.py is still stage 100's (sha256 69506dc9...) and takes --uniform;
#   - the cluster's runai_warm.sh and the fixed-position bank are there.
# Then it copies job.sh into the untracked stage110/ folder (checksum checked; an existing copy must already match)
# and submits. DRY=1 makes the checks and prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
NEW='fixedpos_abl_plain_c8_20k_a100_s([6-9]|1[0-5])(\.log)?$'
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
! ls "$D/runs" "$D/logs" | grep -qE "$NEW" || { echo "a stage 110 run or log already exists on the PC"; exit 1; }
remote "cd $R && ! ls runs logs | grep -qE '$NEW'" || { echo "a stage 110 run or log already exists on the cluster"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
for tag in a b; do
    ! grep -q "burden-s110-$tag" <<< "$jobs" || { echo "a job named burden-s110-$tag already exists"; exit 1; }
done
there=$(remote "sha256sum $R/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || { echo "the cluster's tracked warm.py is not stage 100's (${there:0:12})"; exit 1; }
remote "grep -q -- '\"--uniform\"' $R/warm.py" || { echo "the cluster's warm.py has no --uniform"; exit 1; }
echo "tracked warm.py: ${there:0:12}"
remote "grep -q 'THREADS' $R/runai_warm.sh" || { echo "the cluster's runai_warm.sh is missing or takes no THREADS"; exit 1; }
remote "test -d $R/bank_causal_nofield_fixedpos" || { echo "the fixed-position bank is missing on the cluster"; exit 1; }
here=$(sha256sum "$D/causal/stage110/job.sh" | cut -c1-64)
there=$(remote "sha256sum $R/stage110/job.sh 2> /dev/null || true" | cut -c1-64)
[ -z "$there" ] || [ "$there" = "$here" ] \
    || { echo "$R/stage110/job.sh exists and differs (${there:0:12} vs ${here:0:12})"; exit 1; }
echo "checks passed"
if [ "$there" = "$here" ]; then
    echo "stage110/job.sh already matches (${here:0:12})"
else
    run remote "mkdir -p $R/stage110"
    run scp -q -o BatchMode=yes "$D/causal/stage110/job.sh" "$HOST:$R/stage110/job.sh"
    if [ "${DRY:-0}" != 1 ]; then
        there=$(remote "sha256sum $R/stage110/job.sh" | cut -c1-64)
        [ "$there" = "$here" ] || { echo "checksum differs for stage110/job.sh"; exit 1; }
        echo "copied stage110/job.sh (${here:0:12})"
    fi
fi
for part in "a 6 7 8 9 10" "b 11 12 13 14 15"; do
    read -r tag seeds <<< "$part"
    cmd="cd $REPO && bash $D/stage110/job.sh $seeds > $D/logs/stage110_$tag.log 2>&1"
    run remote "runai training standard submit burden-s110-$tag --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
