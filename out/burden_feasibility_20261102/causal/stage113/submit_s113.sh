#!/bin/bash
# Stage 113 (rule V in HANDOFF section 6, written 2 Dec about 16:35): 96- and 128-unit ADNI codes. Run on the PC with
# the user's OK (2 Dec about 16:30, "i think we should try a wider run to see if adni levels off"), after part C's
# calibration has run. Read-only checks first:
#   - the six run names are new on both machines, and there is no adni/stage113 output yet;
#   - the ADNI bank and its residuals are there, and the tracked warm.py has the recipe's flags;
#   - the cluster's stage90/adni_width.py, stage107/adni_purepy.py and stage109/adni_twonn.py are the PC's, and stage
#     105's anchor table is 9b483b2b54c1, with the bank's manifest present;
#   - runai can list jobs, and neither job name exists.
# It then copies job_s113.sh into the checkout's untracked stage113/ folder (checksum checked) and submits two A100
# jobs, burden-s113-c96 and burden-s113-c128. DRY=1 makes the checks and prints the copy and submit commands.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
WIDTHS="96 128"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE: the cluster's copy must be the PC's
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
    echo "$(basename "$1") matches (${here:0:12})"
}
test -f "$D/causal/stage113/calibration.json" || { echo "part C's calibration has not run"; exit 1; }
for u in $WIDTHS; do
    P=adni_codebatch_predict1_c${u}_20k
    ! ls "$D/runs" "$D/logs" "$D/adni" 2> /dev/null | grep -q "$P" || { echo "$P runs or logs exist on the PC"; exit 1; }
    remote "! ls $R/adni/runs $R/adni/logs $R/runs $R/logs 2> /dev/null | grep -q '$P'" \
        || { echo "$P runs or logs already exist on the cluster"; exit 1; }
done
remote "test ! -e $R/adni/stage113" || { echo "$R/adni/stage113 already exists"; exit 1; }
remote "grep -q 'RESIDUAL DONE' $R/adni/bank_n4_64.residual.log && test -f $R/adni/bank_n4_64/train_t1_res.npy" \
    || { echo "the ADNI bank or its residuals are missing on the cluster"; exit 1; }
for flag in --real --code-batches --code-neighbours --content-units --predict-weight --t1key --residual; do
    remote "grep -q -- '\"$flag\"' $R/warm.py" || { echo "the cluster's warm.py has no $flag"; exit 1; }
done
same "$D/adni_width.py" "$R/stage90/adni_width.py"
same "$D/causal/stage107/adni_purepy.py" "$R/stage107/adni_purepy.py"
same "$D/causal/stage109/adni_twonn.py" "$R/stage109/adni_twonn.py"
table=$(remote "sha256sum $R/adni/stage105/anchors.csv" | cut -c1-12)
[ "$table" = 9b483b2b54c1 ] || { echo "the anchor table is $table, not 9b483b2b54c1"; exit 1; }
remote "test -f $R/adni/bank_n4_64/manifest.csv" || { echo "the bank's manifest is missing"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
for u in $WIDTHS; do
    if grep -q "burden-s113-c$u " <<< "$jobs"; then
        echo "a job named burden-s113-c$u already exists"
        exit 1
    fi
done
echo "checks passed"
run remote "mkdir -p $R/stage113"
run scp -q -o BatchMode=yes "$D/causal/stage113/job_s113.sh" "$HOST:$R/stage113/job_s113.sh"
if [ "${DRY:-0}" != 1 ]; then same "$D/causal/stage113/job_s113.sh" "$R/stage113/job_s113.sh"; fi
for u in $WIDTHS; do
    cmd="cd $REPO && UNITS=$u bash $D/stage113/job_s113.sh > $D/adni/logs/stage113_c$u.log 2>&1"
    run remote "runai training standard submit burden-s113-c$u --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
