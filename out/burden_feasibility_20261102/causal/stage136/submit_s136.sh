#!/bin/bash
# Stage 136 (rules in HANDOFF section 6, written 5 Dec about 17:08, before any result): one Run:ai A100 job of five
# reconstruction runs at 16 units, burden-s136-ae16 (seeds 76-80), running stage 123's job.sh and ae_bank.py unchanged:
# the cluster's copies in stage123/, which must match the PC's (ae_bank.py 755cbae2615f, job.sh c19dc28cd4b5). Nothing
# is copied to the cluster. Run on the PC with the user's OK for Run:ai. Read-only checks first:
#   - the run names are new on both machines;
#   - runai can list jobs (the login is current) and no job named burden-s136-ae16 exists;
#   - the cluster's tracked warm.py is the one the references ran (sha256 69506dc9...), with reference/flags.txt beside
#     it, and the main bank with its residuals is there;
#   - the cluster's stage123/ae_bank.py and stage123/job.sh are the PC's.
# Then it submits and starts wait_s136.sh in the background. DRY=1 makes the checks and prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage136
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
NEW='ssl_ae_recon_restail_t104_causal_nofield_fixedpos_c16_20k_a100_s'
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
AE_SHA=$(sha256sum "$D/causal/stage123/ae_bank.py" | cut -c1-64)
JOB_SHA=$(sha256sum "$D/causal/stage123/job.sh" | cut -c1-64)
[ "${AE_SHA:0:12}" = 755cbae2615f ] && [ "${JOB_SHA:0:12}" = c19dc28cd4b5 ] \
    || { echo "the PC's stage 123 trainer or job script changed since stage 123 ran"; exit 1; }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
! ls "$D/runs" "$D/logs" | grep -qE "$NEW" || { echo "a stage 136 run or log already exists on the PC"; exit 1; }
remote "cd $R && ! ls runs logs | grep -qE '$NEW'" || { echo "a stage 136 run or log already exists on the cluster"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
! grep -q "burden-s136-ae16" <<< "$jobs" || { echo "a job named burden-s136-ae16 already exists"; exit 1; }
there=$(remote "sha256sum $R/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || { echo "the cluster's tracked warm.py is not the references' (${there:0:12})"; exit 1; }
remote "test -f $R/reference/flags.txt" || { echo "reference/flags.txt is missing beside the cluster's warm.py"; exit 1; }
missing=$(remote "for s in train val test; do for v in t1_04 flair; do for x in '' _res; do \
    test -f $R/bank_causal_nofield_fixedpos/\${s}_\${v}\$x.npy || echo \${s}_\${v}\$x; done; done; done")
[ -z "$missing" ] || { echo "the main bank lacks on the cluster: $missing"; exit 1; }
for pair in "ae_bank.py $AE_SHA" "job.sh $JOB_SHA"; do
    read -r f want <<< "$pair"
    got=$(remote "sha256sum $R/stage123/$f 2> /dev/null || true" | cut -c1-64)
    [ "$got" = "$want" ] || { echo "the cluster's stage123/$f is not stage 123's (${got:0:12})"; exit 1; }
done
echo "tracked warm.py ${there:0:12}; stage123/ae_bank.py ${AE_SHA:0:12} and job.sh ${JOB_SHA:0:12} on both machines; checks passed"
cmd="cd $REPO && bash $D/stage123/job.sh 16 76 77 78 79 80 > $D/logs/stage136_ae16.log 2>&1"
run remote "runai training standard submit burden-s136-ae16 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s136.sh" > "$S/wait.log" 2>&1 &
    echo "submitted burden-s136-ae16; wait_s136.sh is watching in the background (log $S/wait.log)"
fi
