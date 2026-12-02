#!/bin/bash
# Stage 90 C (rules in HANDOFF section 6), run on the PC with the user's OK (given 30 Nov about 12:45).
# It first makes read-only checks on the cluster:
#   - the three run names are new on both machines;
#   - the ADNI bank and its residuals are there;
#   - the tracked warm.py has the recipe's flags;
#   - there is no stage 90 C output yet, and no job of this name.
# It then copies job_c.sh and the PC's adni_width.py into the checkout's untracked stage90/ folder (checksums checked).
# Last, it submits one A100 job, burden-s90-c: three training runs side by side, then the analysis.
# DRY=1 makes the checks and only prints the copy and submit commands.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s90-c
P=adni_codebatch_predict1_c20_20k
FILES="adni_width.py causal/stage90/job_c.sh"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
! ls "$D/runs" "$D/logs" "$D/adni" 2> /dev/null | grep -q "$P" || { echo "$P runs or logs exist on the PC"; exit 1; }
remote "! ls $R/adni/runs $R/adni/logs $R/runs $R/logs 2> /dev/null | grep -q '$P'" \
    || { echo "$P runs or logs already exist on the cluster"; exit 1; }
remote "grep -q 'RESIDUAL DONE' $R/adni/bank_n4_64.residual.log && test -f $R/adni/bank_n4_64/train_t1_res.npy" \
    || { echo "the ADNI bank or its residuals are missing on the cluster"; exit 1; }
for flag in --real --code-batches --code-neighbours --content-units --predict-weight --t1key --residual; do
    remote "grep -q -- '\"$flag\"' $R/warm.py" || { echo "the cluster's warm.py has no $flag"; exit 1; }
done
remote "test -f $R/stage90/chart_check.py && test -f $R/stage90/panel_check.py && test -f $R/stage90/pool_check.py" \
    || { echo "B's copied scripts are missing from $R/stage90"; exit 1; }
remote "test ! -e $R/adni/stage90/c" || { echo "$R/adni/stage90/c already exists"; exit 1; }
if remote "runai training standard list --project nglazman 2> /dev/null | grep -q '$JOB'"; then
    echo "a job named $JOB already exists"
    exit 1
fi
for f in $FILES; do
    run scp -q -o BatchMode=yes "$D/$f" "$HOST:$R/stage90/$(basename "$f")"
    if [ "${DRY:-0}" != 1 ]; then
        here=$(sha256sum "$D/$f" | cut -c1-64)
        there=$(remote "sha256sum $R/stage90/$(basename "$f")" | cut -c1-64)
        [ "$here" = "$there" ] || { echo "checksum differs for $f"; exit 1; }
        echo "copied $f (${here:0:12})"
    fi
done
cmd="cd $REPO && bash $D/stage90/job_c.sh > $D/adni/logs/stage90_c.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
