#!/bin/bash
# Stage 136's one rerun (HANDOFF section 6, 5 Dec about 21:30). The first job, burden-s136-ae16, was preempted at 19:30
# by Run:ai's bin packing (resource consolidation), with its runs at steps 10,000-14,000. The restarted pod ran stage
# 123's job.sh from the top, each ae_bank.py stopped on the first attempt's run folder ("exists"), and the job ended
# with no run finished. This resubmits the same five runs as burden-s136-ae16-r1: stage 123's ae_bank.py and job.sh
# unchanged, called through job_s136.sh, which makes a further restart safe (finished seeds kept, unfinished ones moved
# aside and trained again from step 0). Run on the PC with the user's OK for Run:ai. Read-only checks first:
#   - runai can list jobs, burden-s136-ae16 is Completed, and no job named burden-s136-ae16-r1 exists;
#   - no stage 136 run finished on either machine (no log ends in DONE), and no stage 136 run folder is on the PC;
#   - the cluster's tracked warm.py, reference/flags.txt, the main bank, and stage123/ae_bank.py and job.sh, as
#     submit_s136.sh checked them; stage136/job_s136.sh is absent on the cluster or the PC's.
# Then, on the cluster, the first attempt's five run folders and logs go to runs/stage136_preempted/ (moved, not
# deleted) and job_s136.sh is copied to stage136/; on the PC, the first attempt's copied logs go to
# causal/stage136/logs/attempt1/. Then it submits and starts wait_s136.sh (JOB=burden-s136-ae16-r1, log wait_r1.log),
# which starts score_s136.sh when the five runs are back. DRY=1 makes the checks and prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage136
HOST=${HOST:-aicheadnode}
REPO=${REPO:-/nfs/home/nglazman/crl-2/multiview-crl}
R=$REPO/$D
A=ssl_ae_recon_restail_t104_causal_nofield_fixedpos_c16_20k_a100_s
OLD=burden-s136-ae16
JOB=burden-s136-ae16-r1
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
AE_SHA=$(sha256sum "$D/causal/stage123/ae_bank.py" | cut -c1-64)
JOB_SHA=$(sha256sum "$D/causal/stage123/job.sh" | cut -c1-64)
WRAP_SHA=$(sha256sum "$S/job_s136.sh" | cut -c1-64)
[ "${AE_SHA:0:12}" = 755cbae2615f ] && [ "${JOB_SHA:0:12}" = c19dc28cd4b5 ] \
    || { echo "the PC's stage 123 trainer or job script changed since stage 123 ran"; exit 1; }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
! ls "$D/runs" | grep -qE "$A" || { echo "a stage 136 run folder is already on the PC"; exit 1; }
! grep -qsx DONE "$D"/logs/${A}*.log || { echo "a stage 136 run finished (its log on the PC ends in DONE)"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
! grep -q "$JOB" <<< "$jobs" || { echo "a job named $JOB already exists"; exit 1; }
phase=$(remote "runai training standard describe $OLD --project nglazman 2> /dev/null | awk '/^Phase:/{print \$2}'")
[ "$phase" = Completed ] || { echo "$OLD is not Completed (phase ${phase:-?})"; exit 1; }
remote "cd $R && ! grep -qsx DONE logs/${A}*.log" || { echo "a stage 136 run finished on the cluster"; exit 1; }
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
got=$(remote "sha256sum $R/stage136/job_s136.sh 2> /dev/null || true" | cut -c1-64)
[ -z "$got" ] || [ "$got" = "$WRAP_SHA" ] \
    || { echo "the cluster already has a different stage136/job_s136.sh (${got:0:12})"; exit 1; }
echo "$OLD Completed; tracked warm.py ${there:0:12}; stage123/ae_bank.py ${AE_SHA:0:12} and job.sh ${JOB_SHA:0:12} on" \
    "both machines; job_s136.sh ${WRAP_SHA:0:12}; checks passed"
run remote "set -e; cd $R; mkdir -p runs/stage136_preempted; for s in 76 77 78 79 80; do n=$A\$s; \
    if [ -e runs/\$n ]; then mv runs/\$n runs/stage136_preempted/\$n.attempt1; fi; \
    if [ -e logs/\$n.log ]; then mv logs/\$n.log runs/stage136_preempted/\$n.attempt1.log; fi; done; \
    ls runs/stage136_preempted"
run remote "mkdir -p $R/stage136"
run scp -q -o BatchMode=yes "$S/job_s136.sh" "$HOST:$R/stage136/job_s136.sh"
if [ "${DRY:-0}" != 1 ]; then
    got=$(remote "sha256sum $R/stage136/job_s136.sh" | cut -c1-64)
    [ "$got" = "$WRAP_SHA" ] || { echo "the cluster's copy of job_s136.sh does not match (${got:0:12})"; exit 1; }
fi
run mkdir -p "$S/logs/attempt1"
for f in "$D"/logs/${A}*.log "$S/logs/stage136_ae16.log"; do
    if [ -e "$f" ]; then run mv "$f" "$S/logs/attempt1/"; fi
done
cmd="cd $REPO && bash $D/stage136/job_s136.sh >> $D/logs/stage136_ae16.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    JOB=$JOB nohup bash "$S/wait_s136.sh" > "$S/wait_r1.log" 2>&1 &
    echo "submitted $JOB; wait_s136.sh is watching in the background (log $S/wait_r1.log)"
fi
