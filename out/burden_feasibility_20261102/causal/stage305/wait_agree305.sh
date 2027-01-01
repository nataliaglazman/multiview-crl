#!/bin/bash
# Stage 305, seed agreement per parcel: started from memory by submit_agree305.sh. Waits for the scoring job's last line,
# submits one CPU job, copies the aggregates back (checked for subject IDs) and writes agree.txt. Gives up after a day.
set -uo pipefail
S=${S305_HOME:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage305}  # a test sets S305_HOME
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D
TRY=${S305_TRY:-}  # resubmit305.sh sets it: the second scoring job has its own name and log
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
await() {  # await LOG DONE FAILED: until the log's last line holds one of the two words
    local last end=$((SECONDS + 86400))
    while [ "$SECONDS" -lt "$end" ]; do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" | cut -c1-200)
        case "$last" in *"$2"*) return 0 ;; *"$3"*) say "$last"; return 1 ;; esac
        sleep "${S305_POLL:-60}"
    done
    say "gave up waiting for $2 after a day"; return 1
}
say "waiting for the scoring job"
await "stage305_score$TRY.log" "SCORING DONE" "SCORING FAILED" || exit 1
cmd="cd $REPO && bash $D/stage305/job_agree.sh >> $D/adni/logs/stage305_agree.log 2>&1"
for try in $(seq 72); do
    remote "runai training standard submit burden-s305-agree --project nglazman --image aicregistry:5000/nglazman:multiview-crl \
        --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 32G --cpu-memory-limit 64G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\"" && break
    sleep "${S305_POLL:-60}"
    [ -n "$(remote "ls $R/adni/logs/stage305_agree.log 2> /dev/null")" ] && break
    [ "$try" = 72 ] && { say "could not submit the job in 12 hours"; exit 1; }
    say "could not submit the job (is runai logged in?); again in 10 minutes"
    sleep $((9 * ${S305_POLL:-60}))
done
say "submitted burden-s305-agree"
await stage305_agree.log "AGREEMENT DONE" "AGREEMENT FAILED" || exit 1
mkdir -p "$S/logs"
for f in stage305/agree.json stage305/logs/agree.log logs/stage305_agree.log; do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    case "$f" in *.json) to=$S/ ;; *) to=$S/logs/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "$to"; else say "not copied (looks like a subject ID on $n lines): $f"; fi
done
PYTHONPATH=$S:$S/../stage222:$S/../stage288 "$PY" "$S/agree305.py" table "$S/agree.json" --summary "$S/agree.txt"
say "wait_agree305.sh done"
