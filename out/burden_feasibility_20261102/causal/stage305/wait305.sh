#!/bin/bash
# Stage 305 watcher, started from memory by submit305.sh. Every five minutes: how many of the 48 runs are done and how far
# the others are. When all are done it submits the CPU scoring job, copies the aggregates back (each checked for subject
# IDs) and reads the rules into causal/stage305/rules.txt. It trusts the runs' own marks and logs, not Run:ai's list,
# which has shown running jobs as failed or left them out. A job that says it failed stops the watcher.
set -uo pipefail
S=${S305_HOME:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage305}  # a test sets S305_HOME
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D
TRY=${S305_TRY:-}  # resubmit305.sh sets it: the second scoring job has its own name and log
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
while true; do
    state=$(remote "cd $R/adni && echo \"done \$(ls stage305 | grep -c '^DONE_')\"; for f in logs/stage305_s*_?.log; do \
        tail -n 1 \$f | grep -a 'JOB FAILED' | cut -c1-160; done; echo \"steps \$(for f in logs/*_geo16_*.log; do \
        grep -aE '^step +[0-9]+ global' \$f | tail -n 1 | awk '{print \$2}'; done 2> /dev/null | sort -n | uniq -c | awk '{printf \"%s x%s, \", \$2, \$1}')\"")
    say "$(tr '\n' ';' <<< "$state")"
    grep -q 'JOB FAILED' <<< "$state" && { say "a job failed; the watcher stops (nothing scored)"; exit 1; }
    [ "$(awk '$1 == "done" {print $2}' <<< "$state")" = 48 ] && break
    sleep "${S305_POLL:-300}"
done
cmd="cd $REPO && bash $D/stage305/job_score.sh >> $D/adni/logs/stage305_score$TRY.log 2>&1"
for try in $(seq 72); do
    remote "runai training standard submit burden-s305-score$TRY --project nglazman --image aicregistry:5000/nglazman:multiview-crl \
        --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 16 --cpu-core-limit 32 \
        --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\"" && break
    sleep "${S305_POLL:-60}"
    [ -n "$(remote "ls $R/adni/logs/stage305_score$TRY.log 2> /dev/null")" ] && break
    [ "$try" = 72 ] && { say "could not submit the scoring job in 12 hours"; exit 1; }
    say "could not submit the scoring job (is runai logged in?); again in 10 minutes"
    sleep 540
done
say "submitted burden-s305-score$TRY"
while true; do
    sleep "${S305_POLL:-60}"
    last=$(remote "tail -n 1 $R/adni/logs/stage305_score$TRY.log 2> /dev/null" | cut -c1-200)
    case "$last" in *"SCORING DONE"*) break ;; *"SCORING FAILED"*) say "$last"; exit 1 ;; esac
done
say "scored"
mkdir -p "$S/logs" "$S/curves"
for f in $(remote "cd $R/adni && ls stage305/score.json stage305/joined.json stage305/curves/*.json stage305/logs/*.log logs/stage305_*.log logs/*_geo16_*.log"); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    case "$f" in *score.json | *joined.json) to=$S/ ;; */curves/*) to=$S/curves/ ;; *) to=$S/logs/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "$to"; else echo "not copied (looks like a subject ID on $n lines): $f"; fi
done
"$PY" "$S/score305.py" rules "$S/score.json" --summary "$S/rules.txt"
say "wait305.sh done"
