#!/bin/bash
# Stage 100 (rules in HANDOFF section 6, written before submission): AnInfoNCE at 8 units, seeds 6-15, as two Run:ai
# A100 jobs of five (burden-s100-a: 6-10, burden-s100-b: 11-15). Run on the PC with the user's OK (1 Dec about 11:00,
# "let's try the aninfonce experiment"). Read-only checks first:
#   - the run names are new on both machines;
#   - runai can list jobs (the login is current) and neither job name exists;
#   - the cluster's tracked warm.py is still stage 86's (sha256 69506dc9...), which warm_an.py extends;
#   - the cluster's runai_warm.sh takes WARM, and the bank is there.
# Then it copies warm_an.py beside the tracked warm.py and job.sh into the untracked stage100/ folder (checksums
# checked; an existing copy must already match) and submits. DRY=1 makes the checks and prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
NEW='fixedpos_abl_codebatch_predict1_aninfonce_c8_20k_a100_s([6-9]|1[0-5])(\.log)?$'
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
! ls "$D/runs" "$D/logs" | grep -qE "$NEW" || { echo "a stage 100 run or log already exists on the PC"; exit 1; }
remote "cd $R && ! ls runs logs | grep -qE '$NEW'" || { echo "a stage 100 run or log already exists on the cluster"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
for tag in a b; do
    ! grep -q "burden-s100-$tag" <<< "$jobs" || { echo "a job named burden-s100-$tag already exists"; exit 1; }
done
there=$(remote "sha256sum $R/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || { echo "the cluster's tracked warm.py is not stage 86's (${there:0:12})"; exit 1; }
echo "tracked warm.py: ${there:0:12}"
remote "grep -q 'WARM=\${WARM:-warm.py}' $R/runai_warm.sh" || { echo "the cluster's runai_warm.sh does not take WARM"; exit 1; }
remote "test -d $R/bank_causal_nofield_fixedpos" || { echo "the fixed-position bank is missing on the cluster"; exit 1; }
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
copy warm_an.py warm_an.py
copy causal/stage100/job.sh stage100/job.sh
for part in "a 6 7 8 9 10" "b 11 12 13 14 15"; do
    read -r tag seeds <<< "$part"
    cmd="cd $REPO && bash $D/stage100/job.sh $seeds > $D/logs/stage100_$tag.log 2>&1"
    run remote "runai training standard submit burden-s100-$tag --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
