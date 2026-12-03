#!/bin/bash
# Stage 111 (rules in HANDOFF section 6, written before submission): check S10's Euclidean loss at 8 units, seeds 6-15,
# as four Run:ai A100 jobs of five: burden-s111-e-a (arm E, 6-10), -e-b (E, 11-15), -p-a (EP, 6-10), -p-b (EP, 11-15).
# Run on the PC only with the user's OK for Run:ai. Read-only checks first:
#   - the run names are new on both machines;
#   - runai can list jobs (the login is current) and none of the four job names exists;
#   - the cluster's tracked warm.py is still the one stages 76 B, 100 and 110 ran (sha256 69506dc9...), which
#     warm_euc.py extends, with reference/flags.txt beside it;
#   - the cluster's runai_warm.sh takes WARM, and the fixed-position bank is there.
# Then it copies warm_euc.py beside the tracked warm.py (warm.py reads reference/ from its own folder) and job.sh into
# the untracked stage111/ folder (checksums checked; an existing copy must already match) and submits. DRY=1 makes the
# checks and prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
NEW='fixedpos_abl_(codebatch_predict1|plain)_euc_c8_20k_a100_s([6-9]|1[0-5])(\.log)?$'
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
JOBS="e-a e-b p-a p-b"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
! ls "$D/runs" "$D/logs" | grep -qE "$NEW" || { echo "a stage 111 run or log already exists on the PC"; exit 1; }
remote "cd $R && ! ls runs logs | grep -qE '$NEW'" || { echo "a stage 111 run or log already exists on the cluster"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
for tag in $JOBS; do
    ! grep -q "burden-s111-$tag" <<< "$jobs" || { echo "a job named burden-s111-$tag already exists"; exit 1; }
done
there=$(remote "sha256sum $R/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || { echo "the cluster's tracked warm.py is not stage 110's (${there:0:12})"; exit 1; }
echo "tracked warm.py: ${there:0:12}"
remote "test -f $R/reference/flags.txt" || { echo "reference/flags.txt is missing beside the cluster's warm.py"; exit 1; }
remote "grep -q 'WARM=\${WARM:-warm.py}' $R/runai_warm.sh" || { echo "the cluster's runai_warm.sh does not take WARM"; exit 1; }
remote "grep -q 'THREADS' $R/runai_warm.sh" || { echo "the cluster's runai_warm.sh takes no THREADS"; exit 1; }
remote "test -d $R/bank_causal_nofield_fixedpos" || { echo "the fixed-position bank is missing on the cluster"; exit 1; }
echo "checks passed"
copy() {  # SOURCE DEST: copy unless DEST already matches; an existing different DEST stops the submission
    local here there
    here=$(sha256sum "$D/$1" | cut -c1-64)
    there=$(remote "sha256sum $R/$2 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "$2 already matches (${here:0:12})"; return; fi
    [ -z "$there" ] || { echo "$R/$2 exists and differs (${there:0:12} vs ${here:0:12})"; exit 1; }
    run remote "mkdir -p $(dirname "$R/$2")"
    run scp -q -o BatchMode=yes "$D/$1" "$HOST:$R/$2"
    if [ "${DRY:-0}" != 1 ]; then
        there=$(remote "sha256sum $R/$2" | cut -c1-64)
        [ "$there" = "$here" ] || { echo "checksum differs for $2"; exit 1; }
        echo "copied $2 (${here:0:12})"
    fi
}
copy causal/stage111/warm_euc.py warm_euc.py
copy causal/stage111/job.sh stage111/job.sh
for part in "e-a e 6 7 8 9 10" "e-b e 11 12 13 14 15" "p-a p 6 7 8 9 10" "p-b p 11 12 13 14 15"; do
    read -r tag arm seeds <<< "$part"
    cmd="cd $REPO && bash $D/stage111/job.sh $arm $seeds > $D/logs/stage111_$tag.log 2>&1"
    run remote "runai training standard submit burden-s111-$tag --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
