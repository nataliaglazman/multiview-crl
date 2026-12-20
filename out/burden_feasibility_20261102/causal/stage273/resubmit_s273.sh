#!/bin/bash
# Stage 273 resubmission, 20 Dec about 00:00, under the user's "Submit it": the first submission (19 Dec 23:53) was
# refused by Run:ai's admission webhook (all three jobs "Failed" at creation: 'failed calling webhook
# "anyworkload-controller.runai.svc" ... context deadline exceeded'; no pod, no log, nothing ran). Checks that the
# cluster's stage273/ files are the checked ones, that the old watcher is stopped and that nothing ran; deletes only
# those three refused jobs, waits until they are gone, resubmits the same three commands as submit_s273.sh and restarts
# wait_s273.sh. Stage 205's resubmit_s205.sh, adapted.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage273/resubmit_s273.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage273
H_RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_cmapenc_scanonly_s
EXCLUDE="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d"
EXCLUDE="$EXCLUDE --exclude-node h1 --exclude-node h2 --exclude-node h3"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
# 1. the cluster's copies are the checked files
for f in warm.py export273.py job_train.sh job_s273_score.sh score273.py; do same "$S/$f" "$R/stage273/$f"; done
echo "the cluster's stage273/ files are the PC's"
# 2. the old watcher is stopped; the jobs are the refused ones; nothing ran
old=$(cat "$S/wait.pid" 2> /dev/null || true)
if [ -n "$old" ] && kill -0 "$old" 2> /dev/null; then echo "the watcher ($old) still runs: stop it first"; exit 1; fi
for s in 42 1 2; do
    j=burden-s273-h-s$s
    d=$(remote "runai training standard describe $j --project nglazman 2>&1" || true)
    if grep -q "workload not found" <<< "$d"; then echo "$j: not listed"; continue; fi
    grep -q '^Phase: *Failed' <<< "$d" && grep -q 'failed calling webhook' <<< "$d" \
        || { echo "$j is not a job the webhook refused: left alone, stopping"; exit 1; }
    echo "$j: Failed at creation (the admission webhook timed out)"
done
remote "cd $R/adni && for s in 42 1 2; do test ! -e runs/$H_RUN\$s && test ! -e logs/$H_RUN\$s.log \
    && test ! -e stage273/DONE_H_s\$s && test ! -e logs/stage273_H_s\$s.log || exit 1; done" \
    || { echo "a stage 273 run folder, log or DONE file exists: something ran"; exit 1; }
echo "nothing of stage 273 ran (no run folder, training log, job log or DONE file)"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
# 3. delete those three, wait until gone
for s in 42 1 2; do run remote "runai training standard delete burden-s273-h-s$s --project nglazman" > /dev/null || true; done
if [ "${DRY:-0}" != 1 ]; then
    left=3
    for i in $(seq 60); do
        listed=$(remote "runai training standard list --project nglazman 2>&1")
        left=$(awk '$1 ~ /^burden-s273-h-s/' <<< "$listed" | wc -l)
        [ "$left" = 0 ] && break
        sleep 10
    done
    [ "$left" = 0 ] || { echo "$left of the refused jobs not yet deleted"; exit 1; }
    echo "deleted the three refused jobs"
fi
# 4. resubmit, as submit_s273.sh submits
for s in 42 1 2; do
    cmd="cd $REPO && bash $D/stage273/job_train.sh $s > $D/adni/logs/stage273_H_s$s.log 2>&1"
    run remote "runai training standard submit burden-s273-h-s$s --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
# 5. restart the watcher
if [ "${DRY:-0}" != 1 ]; then
    [ -f "$S/wait.log" ] && mv "$S/wait.log" "$S/wait_first.log"
    nohup bash "$S/wait_s273.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "wait_s273.sh restarted (PID $(cat "$S/wait.pid"))"
fi
