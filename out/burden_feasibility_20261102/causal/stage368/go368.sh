#!/bin/bash
# Stage 368's watcher, started from memory:  setsid nohup bash -c "$(cat go368.sh)" go368.sh > wait.log 2>&1 < /dev/null &
# Waits for the cut, submits the ONE approved training job (seed 42, four regions), waits for it, submits the CPU scoring, brings the aggregates back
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
[ "$(sha256sum rules_frozen.md | cut -d' ' -f1)" = "$(cut -d' ' -f1 rules.sha256)" ] || { say "the frozen rules changed"; exit 1; }
ended stage368_cut.log 30 || { say "the cut failed: nothing is trained"; exit 1; }
grep -q 'CHECKED' checks.txt || { say "the checks are not recorded"; exit 1; }
grep -q "window368.py $(sha256sum window368.py | cut -c1-12)" checks.txt && grep -q "job_train.sh $(sha256sum job_train.sh | cut -c1-12)" checks.txt || { say "checks.txt is about other files"; exit 1; }
send window368.py job_train.sh score368.py job_score.sh
submit burden-s368-train-s42 stage368_train_s42.log "$GPU" job_train.sh 42 g02 g06 g09 g10 || exit 1
ended stage368_train_s42.log 300 || { say "training did not finish: nothing is scored"; exit 1; }
submit burden-s368-score stage368_score.log "$CPU" job_score.sh || exit 1
ended stage368_score.log 60 || exit 1
remote "cd $R/adni/stage368 && grep -aqE '[0-9]{3}_S_[0-9]{3,5}' score.json curves/*.json logs/gpu.csv" && { say "a file looks as if it held a subject ID: not copied"; exit 1; }
mkdir -p back && scp -q -o BatchMode=yes "$HOST:$R/adni/stage368/score.json" "$HOST:$R/adni/stage368/gpu_minutes" "$HOST:$R/adni/stage368/logs/gpu.csv" back/ || { say "could not copy the score"; exit 1; }
PYTHONPATH=$S/../stage330:$S/../stage317:$S/../stage305 "$PY" score368.py rules back/score.json --summary rules_step1.txt
say "go368.sh done; $(cat back/gpu_minutes) GPU minutes"
