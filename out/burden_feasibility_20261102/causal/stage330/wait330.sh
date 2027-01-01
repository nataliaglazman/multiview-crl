#!/bin/bash
# Stage 330 watcher, started from memory by submit330.sh: bash -c "$(cat wait330.sh)" wait330.sh ROUND. It submits the round's
# jobs in order: the cut (round 1), the training jobs of jobs_rROUND.txt once the cut is done, the scoring once every run has
# its mark. Then it copies the aggregates back (each checked for subject IDs) and reads the rules. It trusts the jobs' own
# marks and logs, not Run:ai's list, which has shown running jobs as failed or left them out. What it submits is noted in
# submitted.txt, so it can be started again. A job that says it failed stops the watcher; the other jobs go on.
#   S330_SHOW=1 bash wait330.sh ROUND      prints the submissions and stops
set -uo pipefail
S=${S330_HOME:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage330}  # a test sets S330_HOME
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
HOST=aicheadnode REPO=${S330_REPO:-/nfs/home/nglazman/crl-2/multiview-crl} D=out/burden_feasibility_20261102 ROUND=$1
R=$REPO/$D POLL=${S330_POLL:-300}
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
NO_H="--exclude-node h1 --exclude-node h2 --exclude-node h3"
NO_A100="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d"
CPU="$NO_H --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G"
CUT="$NO_H --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 32G --cpu-memory-limit 64G"
GPU="$NO_A100 $NO_H --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 48G --cpu-memory-limit 96G"
submit() {  # NAME LOG RESOURCES SCRIPT...: once, however often the watcher starts; tries for 12 hours if Run:ai refuses
    local name=$1 log=$2 needs=$3 try out
    shift 3
    local cmd="cd $REPO && bash $D/stage330/$* >> $D/adni/logs/$log 2>&1"
    local full="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
    [ -n "${S330_SHOW:-}" ] && { echo "$full"; return 0; }
    grep -qxF "$name" "$S/submitted.txt" 2> /dev/null && return 0
    for try in $(seq 72); do
        out=$(remote "$full" 2>&1) && { echo "$name" >> "$S/submitted.txt"; say "submitted $name"; return 0; }
        grep -qi 'already exists' <<< "$out" && { echo "$name" >> "$S/submitted.txt"; say "$name was already submitted"; return 0; }
        say "could not submit $name ($(tail -n 1 <<< "$out" | cut -c1-160)); again in ten minutes"
        sleep $((2 * POLL))
    done
    say "could not submit $name in 12 hours"
    exit 1
}
train_all() { while read -r name arm seed regions <&3; do submit "$name" "stage330_${name#burden-s330-}.log" "$GPU" job_train.sh "$arm" "$seed" $regions; done 3<<< "$JOBS"; }
JOBS=$(cat "$S/jobs_r$ROUND.txt")
RUNS=$(awk '{n += NF - 3} END {print n}' <<< "$JOBS")
if [ -n "${S330_SHOW:-}" ]; then
    [ "$ROUND" = 1 ] && submit burden-s330-cut stage330_cut.log "$CUT" job_cut.sh
    train_all
    submit "burden-s330-score$ROUND" "stage330_score$ROUND.log" "$CPU" job_score.sh "$ROUND"
    exit 0
fi
ended() {  # LOG: waits until the job's own last line says how it ended
    local last
    while true; do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" | cut -c1-200)
        case "$last" in *"JOB DONE"*) return 0 ;; *"JOB FAILED"*) say "$last"; return 1 ;; esac
        sleep $((POLL / 5 + 1))
    done
}
if [ "$ROUND" = 1 ]; then
    submit burden-s330-cut stage330_cut.log "$CUT" job_cut.sh
    ended stage330_cut.log || { say "the cut failed; the watcher stops (nothing trained)"; exit 1; }
    say "the regions are cut"
fi
train_all
marks=$(while read -r _ arm seed regions; do for g in $regions; do echo "DONE_${arm}_${g}_s$seed"; done; done <<< "$JOBS")
seen=""
while true; do
    state=$(remote "cd $R/adni && ls stage330 | grep '^DONE_.*_s'; for f in logs/stage330_*.log; do tail -n 1 \$f | grep -a 'JOB FAILED' | cut -c1-160 | sed \"s/^/\$(basename \$f): /\"; done; \
        echo \"steps \$(for f in logs/adni_n4_192_[FB]*_g*_s*.log; do tail -c 4000 \$f | grep -aE '^step +[0-9]+ global' | tail -n 1 | awk '{print int(\$2 / 2000) * 2}'; done 2> /dev/null | sort -n | uniq -c | awk '{printf \"%sk x%s, \", \$2, \$1}')\"") || { sleep "$POLL"; continue; }
    n=$(grep -cxF "$marks" <<< "$state")
    line="$n of $RUNS runs done; $(grep '^steps' <<< "$state")"
    [ "$line" != "$seen" ] && say "$line" && seen=$line
    grep 'JOB FAILED' <<< "$state" && { say "a job failed; the watcher stops (nothing scored); the other jobs go on"; exit 1; }
    [ "$n" = "$RUNS" ] && break
    sleep "$POLL"
done
submit "burden-s330-score$ROUND" "stage330_score$ROUND.log" "$CPU" job_score.sh "$ROUND"
ended "stage330_score$ROUND.log" || exit 1
say "scored"
counts=$(remote "cd $R/adni && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' stage330/score_r$ROUND.json stage330/curves/*.json stage330/logs/*.log stage330/logs/r$ROUND/*.log \
    logs/stage330_*.log logs/adni_n4_192_[FB]*_g*_s*.log")
grep -v ':0$' <<< "$counts" | while IFS=: read -r f n; do echo "not copied (looks like a subject ID on $n lines): $f"; done
clean=$(grep ':0$' <<< "$counts" | cut -d: -f1 | tr '\n' ' ')
back=$(mktemp -d "$S/back.XXXX")
remote "cd $R/adni && tar cf - $clean" | tar xf - -C "$back"
mkdir -p "$S/logs/r$ROUND" "$S/curves"
find "$back/stage330/curves" -name '*.json' -exec mv -t "$S/curves" {} +
find "$back/stage330/logs/r$ROUND" -name '*.log' -exec mv -t "$S/logs/r$ROUND" {} +
find "$back" -name '*.log' -exec mv -t "$S/logs" {} +
mv "$back/stage330/score_r$ROUND.json" "$S/" && rm -r "$back"
say "brought back $(wc -w <<< "$clean") of $(wc -l <<< "$counts") files"
cd "$S" && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$S/../stage317:$S/../stage305 "$PY" score330.py rules "score_r$ROUND.json" --summary "rules_r$ROUND.txt"
say "wait330.sh done"
