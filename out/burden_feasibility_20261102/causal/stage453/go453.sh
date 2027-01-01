#!/bin/bash
# Stage 453 (rules: RULES.md): sends its one job without a GPU, once. Refuses without the file APPROVED (Natalia's own words) and without part C's rule, RULES_C.md.
#   DRY=1 bash go453.sh    every check, nothing copied or sent        bash go453.sh    goes on in the background, log wait.log
# From stage 426's go426.sh. It never sends a name that is in submitted.txt. Group results come back to back/.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage453
if [ -z "${DRY:-}" ] && [ -z "${INSIDE:-}" ]; then
    INSIDE=1 setsid nohup bash -c "$(cat "$S/go453.sh")" go453.sh >> "$S/wait.log" 2>&1 < /dev/null &
    sleep 40; tail -n 8 "$S/wait.log"; exit 0
fi
cd "$S" || exit 1
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || halt "another one is running"
sha256sum -c --quiet files.sha256 > /dev/null 2>&1 || halt "files.sha256 does not fit the files"
grep -q "^TRIAL 453 END" trial.log || halt "the rehearsal is missing"
for f in APPROVED RULES_C.md; do [ -s $f ] || { [ -n "${DRY:-}" ] && say "DRY: $f is not there yet, a real start would stop"; } || halt "no file $f: nothing is sent"; done
name=burden-s453-read log=stage453_read.log; touch submitted.txt; mkdir -p back
if ! grep -qxF $name submitted.txt; then
    bad=$(grep '^check ' job453.sh | sed "s#\$A#$D/adni#; s#\$D#$D#; s#^check ##" | ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "cd $REPO; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done; echo checked") || halt "the cluster does not answer"
    [ "$bad" = checked ] || halt "not the checked files on the cluster: $(echo $bad | cut -c1-300)"
    n=$(ssh -o BatchMode=yes "$HOST" "cd $R/adni && sha256sum -c --quiet - && echo whole" < inputs.sha256 2>&1 | tail -n 1); [ "$n" = whole ] || halt "a saved code or reading changed on the cluster"
    there=$(remote "test -e $R/stage453 -o -e $R/adni/stage453 -o -e $R/adni/logs/$log && echo there || echo none"); [ "$there" = none ] || halt "the cluster has a stage 453 already, or does not answer"
    jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" || halt "Run:ai does not answer (login expired?)"
    grep -q "$name " <<< "$jobs" && halt "$name exists on the cluster"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage453/job453.sh >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY RUN PASSES, would send: $cmd"; exit 0; }
    remote "mkdir -p $R/stage453 $R/adni/stage453" || halt "no folder on the cluster"
    for f in files.sha256 $(awk '{print $2}' files.sha256); do
        scp -q -o BatchMode=yes "$f" "$HOST:$R/stage453/$f" && [ "$(remote "sha256sum $R/stage453/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "$f was not copied whole"
    done
    echo $name >> submitted.txt
    out=$(remote "$cmd" 2>&1) || halt "Run:ai refused: $(tail -n 1 <<< "$out" | cut -c1-200)"
    say "sent $name"
fi
[ -n "${DRY:-}" ] && exit 0
for ((i = 0; i < 1440; i++)); do
    last=$(remote "tail -n 1 $R/adni/logs/$log 2> /dev/null" | tr -d '\000' | cut -c1-300)
    case "$last" in *"JOB DONE"*|*"JOB FAILED"*) say "$last"; break ;; esac; sleep 60
done
for f in stage453/result.json stage453/rule.txt logs/$log; do
    n=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "back/$(basename "$f")" || say "not brought back: $f (${n:-missing})"
done
say END
