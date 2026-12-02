#!/bin/bash
# Stage 97 (rules in HANDOFF.md section 6, written before submission): the frozen recipe at 10 units on the main bank,
# seeds 66-75, as two Run:ai A100 jobs of five through the cluster's existing stage85/job.sh (arm acb, the checkout's
# tracked warm.py). Run on the PC: checks the names are new on both machines, that the cluster's stage85/job.sh is the
# PC's and its tracked warm.py stage 86's (sha256), and submits. DRY=1 prints.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
NEW='fixedpos_abl_codebatch_predict1_c10_20k_a100_s(6[6-9]|7[0-5])(\.log)?$'
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd  # the cluster checkout at 3b83c41
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
! ls "$D/runs" "$D/logs" | grep -qE "$NEW" || { echo "a stage 97 run or log already exists on the PC"; exit 1; }
ssh -o BatchMode=yes "$HOST" "cd $REPO/$D && ! ls runs logs | grep -qE '$NEW'" \
    || { echo "a stage 97 run or log already exists on the cluster"; exit 1; }
here=$(sha256sum "$D/causal/stage85/job.sh" | cut -c1-64)
there=$(ssh -o BatchMode=yes "$HOST" "sha256sum $REPO/$D/stage85/job.sh" | cut -c1-64)
[ "$here" = "$there" ] || { echo "the cluster's stage85/job.sh is not the PC's"; exit 1; }
echo "stage85/job.sh: $here"
there=$(ssh -o BatchMode=yes "$HOST" "sha256sum $REPO/$D/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || { echo "the cluster's warm.py is not stage 86's"; exit 1; }
echo "tracked warm.py: $there"
for part in "a 66 67 68 69 70" "b 71 72 73 74 75"; do
    read -r tag seeds <<< "$part"
    cmd="cd $REPO && bash $D/stage85/job.sh acb $seeds"
    run ssh -o BatchMode=yes "$HOST" "runai training standard submit burden-s97-$tag --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
