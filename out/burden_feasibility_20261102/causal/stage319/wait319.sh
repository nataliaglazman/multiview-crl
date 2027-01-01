#!/bin/bash
# Stage 319 watcher, started from memory by submit319.sh. Every five minutes: how many of the six runs are done and how
# far the others are. When all are done it submits the CPU scoring job, copies the totals back (each checked for subject
# IDs) and writes the rules' verdict to causal/stage319/rules.txt. It trusts the runs' own marks and logs, not Run:ai's
# list, which has shown running jobs as failed or left them out. A job that says it failed stops the watcher.
set -uo pipefail
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage319
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
while true; do
    state=$(remote "cd $R/adni && echo \"done \$(ls stage319 | grep -c '^DONE_')\"; for f in logs/stage319_s*.log; do \
        tail -n 1 \$f | grep -a 'JOB FAILED' | cut -c1-160; done; echo \"steps \$(for f in logs/adni_visits_*.log; do \
        grep -aE '^step +[0-9]+ global' \$f | tail -n 1 | awk '{print \$2}'; done 2> /dev/null | sort -n | tr '\n' ' ')\"")
    say "$(tr '\n' ';' <<< "$state")"
    grep -q 'JOB FAILED' <<< "$state" && { say "a job failed; the watcher stops (nothing scored)"; exit 1; }
    [ "$(awk '$1 == "done" {print $2}' <<< "$state")" = 6 ] && break
    sleep "${S319_POLL:-300}"
done
cmd="cd $REPO && bash $D/stage319/job_score.sh >> $D/adni/logs/stage319_score.log 2>&1"
for try in $(seq 72); do
    remote "runai training standard submit burden-s319-score --project nglazman --image aicregistry:5000/nglazman:multiview-crl \
        --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 16 --cpu-core-limit 32 \
        --cpu-memory-request 64G --cpu-memory-limit 128G --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite \
        --command -- bash -c \"$cmd\"" && break
    sleep 60
    found=$(remote "ls $R/adni/logs/stage319_score.log 2> /dev/null") || true
    [ -n "$found" ] && break
    [ "$try" = 72 ] && { say "could not submit the scoring job in 12 hours"; exit 1; }
    say "could not submit the scoring job (is runai logged in?); again in 10 minutes"
    sleep 540
done
say "submitted burden-s319-score"
while true; do
    sleep 60
    last=$(remote "tail -n 1 $R/adni/logs/stage319_score.log 2> /dev/null" | cut -c1-200)
    case "$last" in *"SCORING DONE"*) break ;; *"SCORING FAILED"*) say "$last"; exit 1 ;; esac
done
say "scored"
mkdir -p "$S/logs" "$S/curves"
for f in $(remote "cd $R/adni && ls stage319/score.json stage319/curves/*.json stage319/logs/*.log logs/stage319_*.log logs/adni_visits_*.log"); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    case "$f" in *score.json) to=$S/ ;; */curves/*) to=$S/curves/ ;; *) to=$S/logs/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "$to"; else echo "not copied (looks like a subject ID on $n lines): $f"; fi
done
"$PY" "$S/score319.py" rules "$S/score.json" "$S/rules.txt"
say "wait319.sh done"
