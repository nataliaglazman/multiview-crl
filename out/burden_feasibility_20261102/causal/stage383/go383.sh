#!/bin/bash
# Stage 383's watcher: submits the ONE CPU job once, waits for its last line, brings back group results. Never submits again.
set -uo pipefail
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage383
cd "$S" || exit 1; source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
LOG=$R/adni/logs/stage383_score.log NAME=burden-s383
if ! grep -qxF $NAME submitted.txt 2> /dev/null; then
    [ "$(remote "test -e $R/stage383 -o -e $R/adni/stage383 -o -e $LOG && echo there || echo none")" = none ] || { say "the cluster folder exists or does not answer: stop"; exit 1; }
    remote "mkdir $R/stage383 $R/adni/stage383" || exit 1
    for f in hippo383.py recount383.py codes328.json saved383.json job383.sh rules_frozen.md; do
        scp -q -o BatchMode=yes $f $HOST:$R/stage383/$f && [ "$(remote "sha256sum $R/stage383/$f" | cut -c1-64)" = "$(sha256sum $f | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
    done
    out=$(remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage383/job383.sh >> $D/adni/logs/stage383_score.log 2>&1\"" 2>&1) || { say "Run:ai refused: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo $NAME >> submitted.txt; say "submitted $NAME: $(tail -n 1 <<< "$out" | cut -c1-160)"
fi
for ((n = 0; n < 360; n++)); do
    last=$(remote "tail -n 1 $LOG 2> /dev/null" | cut -c1-250)
    case "$last" in *"JOB DONE"*) say "$last"; break ;; *"JOB FAILED"*) say "$last"; exit 1 ;; esac
    sleep 20
done
[[ "$last" == *"JOB DONE"* ]] || { say "no end after two hours"; exit 1; }
remote "cd $R/adni/stage383 && grep -aqE '[0-9]{3}_S_[0-9]{3,5}' score.json recount.json score.log recount.log" && { say "a file looks as if it held a subject ID: not copied"; exit 1; }
mkdir -p out && scp -q -o BatchMode=yes "$HOST:$R/adni/stage383/{score,recount}.{json,log}" "$HOST:$LOG" out/ || { say "could not copy"; exit 1; }
source env.sh; "$PY" hippo383.py rule out/score.json --out out/rule.txt > /dev/null && say "WATCHER DONE"
