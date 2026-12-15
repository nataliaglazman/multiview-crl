#!/bin/bash
# Stages 205/206 resubmission, 14 Dec ~17:50, on the user's "yes" (restart the four preempted runs) and "maybe dont
# require them to run on an a100". Copies the fixed job_train.sh (a preempted run's partial folder is moved aside and
# trained again from step 0), deletes every job that is not running (the four preempted ones and the six still queued),
# moves the preempted runs' partial folders and job logs to adni/preempted/, resubmits those ten jobs with no node type
# (A100 or V100-32GB; ~10 GB used) and restarts wait_s205.sh. Running jobs are left alone.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage205/resubmit_s205.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage205
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
declare -A TAG=([N]=bscale05 [W]=wd01 [D]=hdrop02 [R]=recon)
name() { local stage=205; [ "$1" = R ] && stage=206; echo "burden-s$stage-${1,,}-s$2"; }
# 1. the fixed job script
run scp -q -o BatchMode=yes "$S/job_train.sh" "$HOST:$R/stage205/job_train.sh"
if [ "${DRY:-0}" != 1 ]; then
    [ "$(sha256sum $S/job_train.sh | cut -c1-64)" = "$(remote "sha256sum $R/stage205/job_train.sh" | cut -c1-64)" ] \
        || { echo "job_train.sh did not copy"; exit 1; }
    echo "job_train.sh copied ($(sha256sum $S/job_train.sh | cut -c1-12))"
fi
# 2. which jobs are not running
list=$(remote "runai training standard list --project nglazman 2>&1")
todo=""
for arm in N W D R; do
    for s in 42 1 2; do
        j=$(name $arm $s)
        phase=$(awk -v j="$j" '$1 == j {print $4}' <<< "$list")
        if [ "$phase" = Running ]; then echo "$j is running: left alone"; continue; fi
        remote "test -e $R/adni/stage20$([ $arm = R ] && echo 6 || echo 5)/DONE_${arm}_s$s" && { echo "$j is done"; continue; }
        todo="$todo $arm:$s"
        echo "$j: ${phase:-not listed}: will be resubmitted"
    done
done
# 3. delete them, wait until gone
for x in $todo; do run remote "runai training standard delete $(name ${x%:*} ${x#*:}) --project nglazman" > /dev/null; done
if [ "${DRY:-0}" != 1 ]; then
    for i in $(seq 60); do
        left=$(remote "runai training standard list --project nglazman 2>&1" | awk '{print $1}' \
            | grep -cE "$(for x in $todo; do printf '^%s$|' "$(name ${x%:*} ${x#*:})"; done | sed 's/|$//')" || true)
        [ "$left" = 0 ] && break
        sleep 10
    done
    [ "$left" = 0 ] || { echo "$left jobs not yet deleted"; exit 1; }
    echo "deleted:$todo"
fi
# 4. move partial runs and old job logs aside
stamp=$(date +%m%d_%H%M%S)
for x in $todo; do
    arm=${x%:*}; s=${x#*:}; stage=205; [ $arm = R ] && stage=206
    run_=adni_n4_96_codebatch_predict1_c20_20k_j3_${TAG[$arm]}_s$s
    run remote "cd $R/adni && P=preempted/${run_}_${stage}_$stamp && for f in runs/$run_ logs/$run_.log \
        stage$stage/exports/$run_.npz logs/stage205_${arm}_s$s.log; do if [ -e \$f ]; then mkdir -p \$P; mv \$f \$P/; echo moved \$f; fi; done"
done
# 5. resubmit with no node type
for x in $todo; do
    arm=${x%:*}; s=${x#*:}
    cmd="cd $REPO && bash $D/stage205/job_train.sh $arm $s > $D/adni/logs/stage205_${arm}_s$s.log 2>&1"
    run remote "runai training standard submit $(name $arm $s) --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\"" > /dev/null
    [ "${DRY:-0}" = 1 ] || echo "resubmitted $(name $arm $s)"
done
# 6. restart the watcher
if [ "${DRY:-0}" != 1 ]; then
    old=$(cat "$S/wait.pid" 2> /dev/null || true)
    [ -n "$old" ] && kill -0 "$old" 2> /dev/null && kill "$old" && echo "stopped the old watcher ($old)"
    [ -f "$S/wait.log" ] && mv "$S/wait.log" "$S/wait_before_resubmit.log"
    nohup bash "$S/wait_s205.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "wait_s205.sh restarted (PID $(cat "$S/wait.pid"))"
fi
