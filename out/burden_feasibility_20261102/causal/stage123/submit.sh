#!/bin/bash
# Stage 123 (rules in HANDOFF section 6, written 4 Dec about 11:35, before any result): four Run:ai A100 jobs of five
# reconstruction runs, burden-s123-ae8-a (8 units, seeds 6-10), -ae8-b (11-15), -ae10-a (10 units, 66-70) and -ae10-b
# (71-75). Run on the PC with the user's OK for Run:ai. Read-only checks first:
#   - the run names are new on both machines;
#   - runai can list jobs (the login is current) and none of the four job names exists;
#   - the cluster's tracked warm.py is the one the references ran (sha256 69506dc9...), with reference/flags.txt beside
#     it, and the main bank with its residuals is there.
# Then it copies ae_bank.py and job.sh into the cluster's stage123/ (checksums checked; an existing copy must already
# match), submits, and starts wait.sh in the background. DRY=1 makes the checks and prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage123
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
NEW='ssl_ae_recon_restail_t104_causal_nofield_fixedpos_c(8|10)_20k_a100_s'
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
! ls "$D/runs" "$D/logs" | grep -qE "$NEW" || { echo "a stage 123 run or log already exists on the PC"; exit 1; }
remote "cd $R && ! ls runs logs | grep -qE '$NEW'" || { echo "a stage 123 run or log already exists on the cluster"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
for tag in ae8-a ae8-b ae10-a ae10-b; do
    ! grep -q "burden-s123-$tag" <<< "$jobs" || { echo "a job named burden-s123-$tag already exists"; exit 1; }
done
there=$(remote "sha256sum $R/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || { echo "the cluster's tracked warm.py is not the references' (${there:0:12})"; exit 1; }
remote "test -f $R/reference/flags.txt" || { echo "reference/flags.txt is missing beside the cluster's warm.py"; exit 1; }
missing=$(remote "for s in train val test; do for v in t1_04 flair; do for x in '' _res; do \
    test -f $R/bank_causal_nofield_fixedpos/\${s}_\${v}\$x.npy || echo \${s}_\${v}\$x; done; done; done")
[ -z "$missing" ] || { echo "the main bank lacks on the cluster: $missing"; exit 1; }
echo "tracked warm.py ${there:0:12}; checks passed"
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
copy causal/stage123/ae_bank.py stage123/ae_bank.py
copy causal/stage123/job.sh stage123/job.sh
for part in "ae8-a 8 6 7 8 9 10" "ae8-b 8 11 12 13 14 15" "ae10-a 10 66 67 68 69 70" "ae10-b 10 71 72 73 74 75"; do
    read -r tag units seeds <<< "$part"
    cmd="cd $REPO && bash $D/stage123/job.sh $units $seeds > $D/logs/stage123_$tag.log 2>&1"
    run remote "runai training standard submit burden-s123-$tag --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait.sh" > "$S/wait.log" 2>&1 &
    echo "submitted the four stage 123 jobs; wait.sh is watching in the background (log $S/wait.log)"
fi
