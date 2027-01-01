#!/bin/bash
# Stage 472 (rules: RULES.md): the export once, after it ended well the scoring once, then group results back. Refuses without APPROVED. From stage 460's go460.sh.
#   DRY=1 bash go472.sh    checks only        bash go472.sh    goes on in the background, log wait.log        TRY=2 bash go472.sh    only after a technical crash of the export
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage472 T=${TRY:+-try$TRY}
if [ -z "${DRY:-}" ] && [ -z "${INSIDE:-}" ]; then
    INSIDE=1 setsid nohup bash -c "$(cat "$S/go472.sh")" go472.sh >> "$S/wait.log" 2>&1 < /dev/null &
    sleep 40; tail -n 8 "$S/wait.log"; exit 0
fi
cd "$S" || exit 1
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || halt "another one is running"
FILES="RULES.md export472.py score472.py again472.py job_export472.sh job_score472.sh inputs.sha256 export_inputs.sha256"
sha256sum -c --quiet files.sha256 > /dev/null 2>&1 && [ "$(awk '{print $2}' files.sha256 | xargs)" = "$FILES" ] || halt "files.sha256 does not fit the files"
grep -q "^TRIAL 472 export END" trial_export.log && grep -q "^TRIAL 472 score END" trial_score.log || halt "a rehearsal is missing"
grep -q "^Natalia" APPROVED || halt "no approval"
touch submitted.txt; mkdir -p back
send() { # NAME LOG RESOURCES SCRIPT
    grep -qxF "$1" submitted.txt && return 0
    jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || halt "Run:ai does not answer: $(tail -n 1 <<< "$jobs" | cut -c1-160)"
    grep -q "$1 " <<< "$jobs" && halt "$1 exists already"
    [ "$(remote "test -e $R/adni/logs/$2 && echo there || echo none" < /dev/null)" = none ] || halt "$2 exists, or the cluster does not answer"
    cmd="runai training standard submit $1 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $3 --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage472/$4 >> $D/adni/logs/$2 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would submit: $cmd"; return 0; }
    echo "$1" >> submitted.txt
    out=$(remote "$cmd" 2>&1 < /dev/null) || halt "Run:ai refused $1: $(tail -n 1 <<< "$out" | cut -c1-200)"
    say "sent $1"
}
fetch() { # FILE under adni, brought back only if no line names a person
    local n; n=$(remote "test -s $R/adni/$1 && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|ses-[0-9A-Za-z]|EPAD[0-9]{3}' $R/adni/$1" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$1" "back/$(basename "$1")" < /dev/null || { say "not brought back: $1 (${n:-missing})"; return 1; }
}
ended() { # LOG: 0 done, 1 failed
    [ -n "${DRY:-}" ] && return 0
    for ((i = 0; i < 1440; i++)); do
        [ -s back/answers.txt ] || { [ -n "$(remote "grep -a ' answers: ANSWERS' $R/adni/logs/$1 2> /dev/null" < /dev/null)" ] && fetch stage472/answers.txt && say "ANSWERS are here"; }
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-400)
        case "$last" in *"JOB DONE"*) say "$last"; return 0 ;; *"JOB FAILED"*) say "$last"; return 1 ;; esac; sleep 45
    done
    say "$1: no end after 18 hours"; return 1
}
if ! grep -q . submitted.txt; then
    [ "$(remote "test -e $R/stage472 -o -e $R/adni/stage472 && echo there || echo none" < /dev/null)" = none ] || halt "the cluster has a stage 472 already, or does not answer"
    for j in job_export472.sh job_score472.sh; do
        bad=$(grep '^check ' $j | sed "s#\$A#$D/adni#; s#\$D#$D#; s#^check ##" | ssh -o BatchMode=yes "$HOST" "cd $REPO; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done; echo checked")
        [ "$bad" = checked ] || halt "not the checked files on the cluster: $(echo $bad | cut -c1-300)"
    done
    n=$(cat inputs.sha256 export_inputs.sha256 | ssh -o BatchMode=yes "$HOST" "cd $R/adni && sha256sum -c --quiet - && echo whole" 2>&1 | tail -n 1); [ "$n" = whole ] || halt "a saved code or reading changed on the cluster"
    if [ -z "${DRY:-}" ]; then
        remote "mkdir $R/stage472 $R/adni/stage472" < /dev/null || halt "no folder on the cluster"
        for f in files.sha256 $FILES; do
            scp -q -o BatchMode=yes "$f" "$HOST:$R/stage472/$f" < /dev/null && [ "$(remote "sha256sum $R/stage472/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "$f was not copied whole"
        done
    fi
fi
if [ -n "${DRY:-}" ] || ! grep -q "JOB DONE export" wait.log 2> /dev/null; then
    send burden-s472-export$T stage472_export$T.log "$GPU --priority very-low --preemptibility preemptible" job_export472.sh
    ended stage472_export$T.log || { fetch logs/stage472_export$T.log; say "the export did not end well"; say END; exit 1; }
fi
send burden-s472-score stage472_score.log "$CPU" job_score472.sh
[ -n "${DRY:-}" ] && { say "DRY RUN PASSES"; exit 0; }
ended stage472_score.log
for f in stage472/{answers.txt,rule.txt,result.json,report.json} logs/stage472_export$T.log logs/stage472_score.log; do fetch $f; done
say END
