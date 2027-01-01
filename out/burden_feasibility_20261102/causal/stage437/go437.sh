#!/bin/bash
# Stage 437's watcher: copies the frozen files, sends the one job once, brings back group results. Needs Natalia's words in approved.txt. DRY=1 in front: checks only, nothing copied or sent.   bash go437.sh
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage437
cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> watcher.lock; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen.sha256 || { say "a frozen file changed"; exit 1; }
grep -q "^Natalia" approved.txt 2> /dev/null || [ -n "${DRY:-}" ] || { say "no approval in approved.txt: nothing is sent"; exit 1; }
fetch() { # FILE under adni
    local n; n=$(remote "test -s $R/adni/$1 && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$1" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$1" back/ < /dev/null || say "not copied: $1 (${n:-missing})"
}
name=burden-s437-inside log=stage437_inside.log
mkdir -p back
if ! grep -qxF $name submitted.txt 2> /dev/null; then
    jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { say "Run:ai does not answer: $(tail -n 1 <<< "$jobs" | cut -c1-160)"; exit 1; }
    grep -q "$name " <<< "$jobs" && { say "$name exists already: stop"; exit 1; }
    [ "$(remote "test -e $R/stage437 -o -e $R/adni/stage437 -o -e $R/adni/logs/$log && echo there || echo none" < /dev/null)" = none ] || { say "stage 437 is on the cluster already, or it does not answer: stop"; exit 1; }
    list=$(grep '^check ' job_437.sh | grep -v 'check \$H/' | sed 's/^check //; s#\$A#'"$D"'/adni#; s#\$D#'"$D"'#')
    bad=$(ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "cd $REPO; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done; echo checked" <<< "$list") || { say "the cluster does not answer"; exit 1; }
    [ "$bad" = checked ] || { say "not the checked files on the cluster: $(echo $bad | cut -c1-400)"; exit 1; }
    say "$(wc -l <<< "$list") files on the cluster are the checked ones"
    n=$(remote "ls $R/adni/stage432/bias_run/bias/*_0_side.npz 2> /dev/null | wc -l" < /dev/null); say "stage 432's bias: $n of 36 sets are there (the job waits for them before its last step)"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage437/job_437.sh >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would submit: $cmd"; exit 0; }
    remote "mkdir $R/stage437 $R/adni/stage437" < /dev/null || exit 1
    for f in NOTES.md export437.py read437.py recount437.py job_437.sh; do
        scp -q -o BatchMode=yes "$f" "$HOST:$R/stage437/$f" < /dev/null && [ "$(remote "sha256sum $R/stage437/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { say "$f was not copied whole"; exit 1; }
    done
    say "files copied and checked"
    echo $name >> submitted.txt
    out=$(remote "$cmd" 2>&1 < /dev/null) || { say "Run:ai refused $name: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    say "submitted $name: $(tail -n 1 <<< "$out" | cut -c1-160)"
fi
[ -n "${DRY:-}" ] && exit 0
last=""
for ((n = 0; n < 1440; n++)); do
    last=$(remote "tail -n 1 $R/adni/logs/$log 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-400)
    case "$last" in *"JOB DONE"* | *"JOB FAILED"*) break ;; esac
    sleep 30
done
say "$last"
for f in stage437/{gate,result,bias}.json stage437/{draws,bias_draws}.npz stage437/{rule,bias}.txt stage437/measures.csv stage437/logs/{export,arms,result,recount,bias,biasresult}.log logs/$log; do fetch $f; done
case "$last" in *"JOB DONE"*) say "WATCHER DONE" ;; *) say "WATCHER STOPS: the job did not end well; no second try" ;; esac
