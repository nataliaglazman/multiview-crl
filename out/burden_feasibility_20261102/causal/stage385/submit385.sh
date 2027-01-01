#!/bin/bash
# Stage 385: submits ONE Run:ai A100 job, burden-s385 (the user, 28 Dec 2026 06:10 GMT: "Yes"). Read-only checks first; DRY=1 stops after them. Deletes nothing.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
[ $# = 0 ] || { echo "takes no arguments"; exit 1; }
D=out/burden_feasibility_20261102 T=out/burden_feasibility_20261102/causal/stage385 HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl; R=$REPO/$D
remote() { ssh -n -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@"; }
stop() { echo "STOP: $1"; exit 1; }
bash -n $T/job385.sh
grep -q "check stage385/train385.py $(sha256sum $T/train385.py | cut -c1-12)$" $T/job385.sh || stop "the job does not name this trainer"
jobs=$(remote "runai training standard list --project nglazman --page-size 400 2>&1") || stop "runai cannot list jobs: $(tail -2 <<< "$jobs")"
! grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" || stop "runai is not logged in"
! grep -q "burden-s385" <<< "$jobs" || stop "a stage 385 job already exists"
names=$(remote "ls $R/runs $R/logs"; ls $D/runs $D/logs)
! grep -q "ae_recon_jit2rot3" <<< "$names" || stop "a stage 385 run or log already exists"
remote "test ! -e $R/stage385" || stop "the cluster already has a stage385 folder"
while read -r _ f s; do [ "$(remote "sha256sum $R/$f" | cut -c1-12)" = "$s" ] || stop "$f on the cluster is not the checked one"; done < <(grep '^check ' $T/job385.sh | grep -v stage385)
files="train_t1_04.npy train_flair.npy train_t1_04_res.npy train_flair_res.npy train_vox.npy train_zc.npy val_t1_04.npy val_flair.npy val_t1_04_res.npy val_flair_res.npy val_vox.npy val_zc.npy"
here=$(cd $D/bank_causal_nofield_fixedpos && stat -c '%n %s' $files); there=$(remote "cd $R/bank_causal_nofield_fixedpos && stat -c '%n %s' $files")
[ "$here" = "$there" ] || stop "the cluster's scans differ in size"
echo "checks passed"
[ "${DRY:-0}" = 1 ] && exit 0
remote "mkdir -p $R/stage385/logs"
for f in train385.py job385.sh; do
    scp -q -o BatchMode=yes "$T/$f" "$HOST:$R/stage385/$f"
    [ "$(sha256sum "$T/$f" | cut -c1-64)" = "$(remote "sha256sum $R/stage385/$f" | cut -c1-64)" ] || stop "$f copied wrongly"
done
cmd="cd $REPO && bash $D/stage385/job385.sh >> $D/stage385/logs/job.log 2>&1"
remote "runai training standard submit burden-s385 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --backoff-limit 20 \
    --node-type A100 --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "submitted burden-s385 at $(date -u '+%F %T') UTC"
