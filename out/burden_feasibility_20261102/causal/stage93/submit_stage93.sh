#!/bin/bash
# Stage 93 (rules in HANDOFF.md section 6, written before submission): one Run:ai A100 job continuing stage 86b's seed 4
# at three learning rates (job.sh). Run on the PC: checks the names are new on both machines, that the cluster's start
# model is the PC's and its tracked warm.py is stage 86's (sha256), copies job.sh and stage 93's warm.py to the
# cluster's untracked stage93/ folder (checksums checked) and submits. DRY=1 prints.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_plus40k_plus60k_plus60k
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd  # stage 86's: the cluster checkout at 3b83c41
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
! ls "$D/runs" "$D/logs" | grep -q "${P}_plus20k" || { echo "a stage 93 run or log already exists on the PC"; exit 1; }
ssh -o BatchMode=yes "$HOST" "cd $REPO/$D && ! ls runs logs | grep -q ${P}_plus20k" \
    || { echo "a stage 93 run or log already exists on the cluster"; exit 1; }
here=$(sha256sum "$D/runs/${P}_a100_s4/model.pt" | cut -c1-64)
there=$(ssh -o BatchMode=yes "$HOST" "sha256sum $REPO/$D/runs/${P}_a100_s4/model.pt" | cut -c1-64)
[ "$here" = "$there" ] || { echo "the start model differs"; exit 1; }
echo "start s4: $here"
there=$(ssh -o BatchMode=yes "$HOST" "sha256sum $REPO/$D/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || { echo "the cluster's warm.py is not stage 86's"; exit 1; }
echo "tracked warm.py: stage 86's ($there)"
run ssh -o BatchMode=yes "$HOST" "mkdir -p $REPO/$D/stage93"
for f in job.sh warm.py; do
    run scp -q -o BatchMode=yes "$D/causal/stage93/$f" "$HOST:$REPO/$D/stage93/$f"
    if [ "${DRY:-0}" != 1 ]; then
        here=$(sha256sum "$D/causal/stage93/$f" | cut -c1-64)
        there=$(ssh -o BatchMode=yes "$HOST" "sha256sum $REPO/$D/stage93/$f" | cut -c1-64)
        [ "$here" = "$there" ] || { echo "checksum differs for $f"; exit 1; }
        echo "copied $f ($here)"
    fi
done
cmd="cd $REPO && bash $D/stage93/job.sh"
run ssh -o BatchMode=yes "$HOST" "runai training standard submit burden-s93-lr --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
