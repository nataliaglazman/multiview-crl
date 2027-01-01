#!/bin/bash
# Stage 368's watcher, started from memory:  setsid nohup bash -c "$(cat go368b.sh)" go368b.sh >> wait.log 2>&1 < /dev/null &
# Second watcher (27 Dec 13:30 GMT; go368.sh is the first). Submits no training: it waits for the running one, submits the CPU scoring (and tries again
# every five minutes if Run:ai refuses, for instance because the login has expired), brings the aggregates back
# and applies the rules. It submits each job once (submitted.txt), trusts the jobs' own last lines and not Run:ai's list, and never submits again after a
# failure. It touches no other job.
set -uo pipefail
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage368
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
cd "$S" || exit 1
source "$S/resources.sh"
say() { echo "$(date '+%F %H:%M') $*"; }
ended() {  # LOG SECONDS
    local last
    while true; do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" | cut -c1-250)
        case "$last" in *"JOB DONE"*) say "$last"; return 0 ;; *"JOB FAILED"*) say "$last"; return 1 ;; esac
        sleep "$2"
    done
}
send() { for f in "$@"; do scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage368/$f" && [ "$(remote "sha256sum $R/stage368/$f" | cut -c1-12)" = "$(sha256sum "$S/$f" | cut -c1-12)" ] || { say "$f was not copied whole"; exit 1; }; done; }
exec 9> "$S/watcher.lock"; flock -n 9 || { say "another watcher holds the lock: this one stops"; exit 1; }
[ "$(sha256sum rules_frozen.md | cut -d' ' -f1)" = "$(cut -d' ' -f1 rules.sha256)" ] || { say "the frozen rules changed"; exit 1; }
WAIT=${WAIT:-300}
score_once() {  # submits the scoring until Run:ai accepts it; at most one job, because the name is fixed and Run:ai refuses a second of that name
    local name=burden-s368-score cmd out n=0
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage368/job_score.sh >> $D/adni/logs/stage368_score.log 2>&1\""
    while true; do
        grep -qxF "$name" "$S/submitted.txt" && { say "the scoring was submitted before"; return 0; }
        case "$(remote "test -e $R/adni/logs/stage368_score.log && echo started || echo none")" in
            started) echo "$name" >> "$S/submitted.txt"; say "the scoring job has already started"; return 0 ;;
            none)
                if out=$(remote "$cmd" 2>&1) && ! grep -qiE 'authentication failed|expired|runai login|unauthorized' <<< "$out"; then
                    echo "$name" >> "$S/submitted.txt"; say "submitted $name"; return 0
                fi
                grep -qi 'already exists' <<< "$out" && { echo "$name" >> "$S/submitted.txt"; say "$name exists already"; return 0; }
                if grep -qiE 'authentication failed|expired|runai login|unauthorized' <<< "$out"; then say "RUN:AI LOGIN EXPIRED: training is done, the scoring waits for Natalia to log in again; next try in $WAIT s"
                else say "Run:ai refused the scoring ($(tail -n 1 <<< "$out" | cut -c1-160)); next try in $WAIT s"; fi ;;
            *) say "the cluster did not answer; next try in $WAIT s" ;;
        esac
        n=$((n + 1)); [ $n -lt 288 ] || { say "gave up submitting the scoring after $n tries"; return 1; }
        sleep "$WAIT"
    done
}
ended stage368_train_s42.log $WAIT || { say "training did not finish: nothing is scored"; exit 1; }
[ "$(remote "cd $R/adni/stage368 && ls DONE_g02_s42 DONE_g06_s42 DONE_g09_s42 DONE_g10_s42 2> /dev/null | wc -l")" = 4 ] || { say "a region has no done mark: nothing is scored"; exit 1; }
score_once || exit 1
ended stage368_score.log 60 || exit 1
remote "cd $R/adni/stage368 && grep -aqE '[0-9]{3}_S_[0-9]{3,5}' score.json curves/*.json logs/gpu.csv" && { say "a file looks as if it held a subject ID: not copied"; exit 1; }
mkdir -p back && scp -q -o BatchMode=yes "$HOST:$R/adni/stage368/score.json" "$HOST:$R/adni/stage368/gpu_minutes" "$HOST:$R/adni/stage368/logs/gpu.csv" back/ || { say "could not copy the score"; exit 1; }
PYTHONPATH=$S/../stage330:$S/../stage317:$S/../stage305 "$PY" score368.py rules back/score.json --summary rules_step1.txt
say "go368b.sh done; $(cat back/gpu_minutes) GPU minutes"
