#!/bin/bash
# Stage 377's watcher: submits the ONE CPU job once, waits for its last line, brings back group results, applies the rules. Never submits again.
set -uo pipefail
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage377
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c rules.sha256 > /dev/null || { say "the frozen rules changed"; exit 1; }
LOG=$R/adni/logs/stage377.log NAME=burden-s377
if ! grep -qxF $NAME submitted.txt 2> /dev/null; then
    [ "$(remote "test -e $R/stage377 -o -e $R/adni/stage377 -o -e $LOG && echo there || echo none")" = none ] || { say "the cluster folder exists or does not answer: stop"; exit 1; }
    remote "mkdir $R/stage377 $R/adni/stage377" || exit 1
    for f in extra377.py job377.sh rules377.md; do
        scp -q -o BatchMode=yes $f $HOST:$R/stage377/$f && [ "$(remote "sha256sum $R/stage377/$f" | cut -c1-64)" = "$(sha256sum $f | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
    done
    out=$(remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage377/job377.sh >> $D/adni/logs/stage377.log 2>&1\"" 2>&1) || { say "Run:ai refused: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo $NAME >> submitted.txt; say "submitted $NAME: $(tail -n 1 <<< "$out" | cut -c1-160)"
fi
for ((n = 0; n < 960; n++)); do
    last=$(remote "tail -n 1 $LOG 2> /dev/null" | cut -c1-250)
    case "$last" in *"JOB DONE"*) say "$last"; break ;; *"JOB FAILED"*) say "$last"; exit 1 ;; esac
    sleep 30
done
[[ "$last" == *"JOB DONE"* ]] || { say "no end after eight hours"; exit 1; }
remote "grep -aqE '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage377/score.json" && { say "looks as if it held a subject ID: not copied"; exit 1; }
mkdir -p back && scp -q -o BatchMode=yes "$HOST:$R/adni/stage377/score.json" "$HOST:$LOG" back/ || { say "could not copy"; exit 1; }
source env.sh
"$PY" extra377.py rules back/score.json --ref330 ../stage330/score_r1.json --ref294 ../stage294/score.json --homes ../stage320/homes.json --out . > /dev/null && say "WATCHER DONE"
