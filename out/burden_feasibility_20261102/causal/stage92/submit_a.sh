#!/bin/bash
# Stage 92 A (rules in HANDOFF section 6, written 30 Nov before any of its runs): the frozen recipe at 11 units on the
# quarter (sections) bank, seeds 56-65, through stage 87's job.sh, as two Run:ai A100 jobs of five. Run on the PC with
# the user's OK (given 30 Nov about 13:00).
# Checks first, read-only on the cluster:
#   - the ten names are new on both machines;
#   - the cluster's bank matches the PC's (every file's size);
#   - the cluster's stage87/job.sh is the PC's;
#   - no job of either name exists.
# DRY=1 makes the checks and prints the submit commands.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
BANK=bank_causal_nofield_sections4
NEW=sections4_abl_codebatch_predict1_c11_20k
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
! ls "$D/runs" "$D/logs" | grep -q "$NEW" || { echo "stage 92 A's runs or logs already exist on the PC"; exit 1; }
remote "cd $R && ! ls runs logs | grep -q '$NEW'" || { echo "stage 92 A's runs or logs already exist on the cluster"; exit 1; }
SRC=$(readlink -f "$D/$BANK")
here=$(cd "$SRC" && find . -type f -printf '%P %s\n' | sort | sha256sum | cut -c1-64)
there=$(remote "cd $R/$BANK && find . -type f -printf '%P %s\n' | sort | sha256sum" | cut -c1-64)
[ "$here" = "$there" ] || { echo "the bank's files or sizes differ on the cluster"; exit 1; }
a=$(sha256sum "$D/causal/stage87/job.sh" | cut -c1-64)
b=$(remote "sha256sum $R/stage87/job.sh" | cut -c1-64)
[ "$a" = "$b" ] || { echo "the cluster's stage87/job.sh differs from the PC's"; exit 1; }
for tag in s11a s11b; do
    if remote "runai training standard list --project nglazman 2> /dev/null | grep -q 'burden-s92-$tag'"; then
        echo "a job named burden-s92-$tag already exists"
        exit 1
    fi
done
echo "checks passed: names new, bank and job.sh match"
for part in "s11a 56 57 58 59 60" "s11b 61 62 63 64 65"; do
    read -r tag seeds <<< "$part"
    cmd="cd $REPO && bash $D/stage87/job.sh 11 $seeds"
    run remote "runai training standard submit burden-s92-$tag --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
