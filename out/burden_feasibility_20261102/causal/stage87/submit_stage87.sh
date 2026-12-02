#!/bin/bash
# Stage 87 (rules in HANDOFF.md section 6, written before the bank and the runs): copies the sections bank to the
# cluster (rsync; every file's size and the small arrays' sha256 compared), copies job.sh (checksum checked), and
# submits three Run:ai A100 jobs: 10 units at seeds 56-60 and 61-65, 8 units at seeds 56-60. Run on the PC; DRY=1
# prints the commands.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
BANK=bank_causal_nofield_sections4
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
grep -q "BANK DONE" "$D/$BANK.log" && grep -q "RESIDUAL DONE" "$D/$BANK.residual.log" \
    || { echo "the bank or its residuals are not finished"; exit 1; }
! ls "$D/runs" "$D/logs" | grep -q sections4_ || { echo "stage 87's runs or logs already exist on the PC"; exit 1; }
ssh -o BatchMode=yes "$HOST" "cd $REPO/$D && ! ls runs logs | grep -q sections4_" \
    || { echo "stage 87's runs or logs already exist on the cluster"; exit 1; }
SRC=$(readlink -f "$D/$BANK")
run rsync -a "$SRC/" "$HOST:$REPO/$D/$BANK/"
if [ "${DRY:-0}" != 1 ]; then
    here=$(cd "$SRC" && find . -type f -printf '%P %s\n' | sort | sha256sum | cut -c1-64)
    there=$(ssh -o BatchMode=yes "$HOST" "cd $REPO/$D/$BANK && find . -type f -printf '%P %s\n' | sort | sha256sum" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "the bank's files or sizes differ on the cluster"; exit 1; }
    for f in train_zc.npy test_zc.npy test_cells.npy train_t1_04_res.npy; do
        a=$(sha256sum "$SRC/$f" | cut -c1-64)
        b=$(ssh -o BatchMode=yes "$HOST" "sha256sum $REPO/$D/$BANK/$f" | cut -c1-64)
        [ "$a" = "$b" ] || { echo "$f differs on the cluster"; exit 1; }
    done
    echo "bank copied and checked ($(du -shL "$SRC" | cut -f1))"
fi
run ssh -o BatchMode=yes "$HOST" "mkdir -p $REPO/$D/stage87"
run scp -q -o BatchMode=yes "$D/causal/stage87/job.sh" "$HOST:$REPO/$D/stage87/job.sh"
if [ "${DRY:-0}" != 1 ]; then
    here=$(sha256sum "$D/causal/stage87/job.sh" | cut -c1-64)
    there=$(ssh -o BatchMode=yes "$HOST" "sha256sum $REPO/$D/stage87/job.sh" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "checksum differs for job.sh"; exit 1; }
    echo "copied job.sh ($here)"
fi
for part in "s10a 10 56 57 58 59 60" "s10b 10 61 62 63 64 65" "s8 8 56 57 58 59 60"; do
    read -r tag units seeds <<< "$part"
    cmd="cd $REPO && bash $D/stage87/job.sh $units $seeds"
    run ssh -o BatchMode=yes "$HOST" "runai training standard submit burden-s87-$tag --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
