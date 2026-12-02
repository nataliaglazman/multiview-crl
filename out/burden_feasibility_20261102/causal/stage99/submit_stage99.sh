#!/bin/bash
# Stage 99 (rules in HANDOFF.md section 6, written before submission): the frozen recipe on the main bank at 16, 24
# and 32 units, seeds 76-80, as three Run:ai A100 jobs of five through stage99/job.sh (stage 85's acb arm with the
# width as an argument) and the checkout's tracked warm.py. Run on the PC: checks that runai can list jobs, that the
# names are new on both machines and that the cluster's tracked warm.py is stage 86's (sha256); copies job.sh to the
# cluster's stage99/ and checks it arrived intact; submits. DRY=1 prints the submissions instead.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
NEW='fixedpos_abl_codebatch_predict1_c(16|24|32)_20k_a100_s(7[6-9]|80)(\.log)?$'
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd  # the cluster checkout at 3b83c41
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
ssh -o BatchMode=yes "$HOST" "runai training list --project nglazman > /dev/null 2>&1" \
    || { echo "runai cannot list jobs on $HOST: log in again first"; exit 1; }
! ls "$D/runs" "$D/logs" | grep -qE "$NEW" || { echo "a stage 99 run or log already exists on the PC"; exit 1; }
ssh -o BatchMode=yes "$HOST" "cd $REPO/$D && ! ls runs logs | grep -qE '$NEW'" \
    || { echo "a stage 99 run or log already exists on the cluster"; exit 1; }
there=$(ssh -o BatchMode=yes "$HOST" "sha256sum $REPO/$D/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || { echo "the cluster's warm.py is not stage 86's"; exit 1; }
echo "tracked warm.py: $there"
here=$(sha256sum "$D/causal/stage99/job.sh" | cut -c1-64)
ssh -o BatchMode=yes "$HOST" "mkdir -p $REPO/$D/stage99"
scp -q -o BatchMode=yes "$D/causal/stage99/job.sh" "$HOST:$REPO/$D/stage99/job.sh"
there=$(ssh -o BatchMode=yes "$HOST" "sha256sum $REPO/$D/stage99/job.sh" | cut -c1-64)
[ "$here" = "$there" ] || { echo "stage99/job.sh did not arrive intact"; exit 1; }
echo "stage99/job.sh: $here"
for W in 16 24 32; do
    cmd="cd $REPO && bash $D/stage99/job.sh $W 76 77 78 79 80"
    run ssh -o BatchMode=yes "$HOST" "runai training standard submit burden-s99-c$W --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
