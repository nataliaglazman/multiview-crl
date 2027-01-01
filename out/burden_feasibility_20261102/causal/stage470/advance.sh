#!/bin/bash
# One idempotent check. Use --watch to wait locally between checks. No GPU requests here.
set -euo pipefail
cd "$(dirname "$0")"
source ../stage368/resources.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
exec 9>advance.lock
flock -n 9 || { echo "watcher already running"; exit 0; }
sha256sum --quiet -c train.sha256
sha256sum --quiet -c score.sha256
watch=${1:-once}
[[ $watch == once || $watch == --watch ]]
fetch() {
    mkdir -p back
    for f in result.json groups.npz decision.txt receipt.sha256; do
        scp -q -o BatchMode=yes "$HOST:$R/adni/stage470/score/$f" "back/$f"
    done
    (cd back && sha256sum --quiet -c receipt.sha256)
    "$PY" recount.py back > back/recount.tmp
    diff -q <(tail -1 back/decision.txt) <(tail -1 back/recount.tmp)
    mv back/recount.tmp back/recount.txt
    "$PY" report.py back RESULTS.md
    cat back/recount.txt
}
score() {
    if grep -qxF 'burden-s470-score' submitted.txt; then return 0; fi
    local list
    list=$(remote "runai training standard list --project nglazman")
    grep -q Workload <<< "$list" || return 1
    if grep -qw burden-s470-score <<< "$list"; then
        echo "burden-s470-score" >> submitted.txt
        return 0
    fi
    remote "cd $R && test ! -e adni/stage470/logs/submit_score.log && cd stage470 && sha256sum --quiet -c train.sha256"
    scp -q -o BatchMode=yes score470.py recount.py job_score.sh score.sha256 "$HOST:$R/stage470/"
    remote "cd $R/stage470 && sha256sum --quiet -c score.sha256 && cd $REPO && runai training standard submit burden-s470-score --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 10 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage470/job_score.sh >> $D/adni/stage470/logs/submit_score.log 2>&1\""
    echo "burden-s470-score" >> submitted.txt
}
while true; do
    if [[ -f back/recount.txt ]]; then
        (cd back && sha256sum --quiet -c receipt.sha256)
        "$PY" recount.py back
        "$PY" report.py back RESULTS.md
        exit 0
    fi
    status=$(remote "cd $R/adni/stage470 && bash -s" <<'STATUS'
set -eu
if [[ -s score/receipt.sha256 ]]; then
    (cd score && sha256sum --quiet -c receipt.sha256)
    echo FINISHED
elif grep -qs 'SCORE FAILED' logs/submit_score.log; then
    echo FAILED_SCORE
elif [[ -f logs/submit_score.log ]]; then
    echo SCORING
else
    ready=0
    for task in {pair,local}_s{42,1,2}; do
        if tail -1 "logs/submit_$task.log" 2>/dev/null | grep -q 'JOB FAILED'; then
            echo "FAILED_TRAINING $task"; exit
        fi
    done
    for name in {contrast,auto,local}_s{42,1,2}; do
        if [[ -s DONE_$name ]]; then
            ready=$((ready+1))
        elif [[ ! -f logs/$name.log ]]; then
            echo "$name waiting"
        else
            step=$(awk '/^step +[0-9]+ global/ { x=$2 } END {print int(x)}' "logs/$name.log" 2>/dev/null || echo 0)
            echo "$name $step"
        fi
    done
    if [[ $ready == 9 ]]; then echo READY; else echo "TRAINING $ready"; fi
fi
STATUS
    ) || { echo "$(date -u) connection failed"; [[ $watch == --watch ]] || exit 1; sleep 300; continue; }
    echo "$(date -u) $status"
    case "$status" in
        FINISHED) fetch; exit 0 ;;
        *FAILED*) exit 1 ;;
        READY) score ;;
        SCORING|*TRAINING*) ;;
        *) exit 1 ;;
    esac
    if [[ $watch != --watch ]]; then exit 0; fi
    sleep 300
done
