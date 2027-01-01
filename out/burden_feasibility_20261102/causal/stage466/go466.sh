#!/bin/bash
# Stage 466 (rules: RULES.md): sends its one job without a GPU, once. Refuses without the file APPROVED (Natalia's own words).
#   DRY=1 bash go466.sh    every check, nothing copied or sent        bash go466.sh    goes on in the background, log wait.log
# If anything is not as expected it sends nothing. From stage 457's go457.sh.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage466
if [ -z "${DRY:-}" ] && [ -z "${INSIDE:-}" ]; then
    INSIDE=1 setsid nohup bash -c "$(cat "$S/go466.sh")" go466.sh >> "$S/wait.log" 2>&1 < /dev/null &
    sleep 40; tail -n 8 "$S/wait.log"; exit 0
fi
cd "$S" || exit 1
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || halt "another one is running"
sha256sum -c --quiet files.sha256 > /dev/null 2>&1 || halt "files.sha256 does not fit the files"
for w in adds nothing kinds; do grep -q "^TRIAL 466 $w END" trial_$w.log || halt "the rehearsal of $w is missing"; done
for f in APPROVED; do [ -s $f ] || { [ -n "${DRY:-}" ] && say "DRY: $f is not there yet, a real start would stop"; } || halt "no file $f: nothing is sent"; done
name=burden-s466-read log=stage466_read.log; touch submitted.txt; mkdir -p back
if ! grep -qxF $name submitted.txt; then
    bad=$(grep '^check ' job466.sh | sed "s#\$A#$D/adni#; s#\$D#$D#; s#^check ##" | ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "cd $REPO; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done; echo checked") || halt "the cluster does not answer"
    [ "$bad" = checked ] || halt "not the checked files on the cluster: $(echo $bad | cut -c1-300)"
    n=$(ssh -o BatchMode=yes "$HOST" "cd $R/adni && sha256sum -c --quiet - && echo whole" < inputs.sha256 2>&1 | tail -n 1); [ "$n" = whole ] || halt "a saved code or reading changed on the cluster"
    there=$(remote "test -e $R/stage466 -o -e $R/adni/stage466 -o -e $R/adni/logs/$log && echo there || echo none"); [ "$there" = none ] || halt "the cluster has a stage 466 already, or does not answer"
    jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" || halt "Run:ai does not answer (login expired?)"
    grep -q "$name " <<< "$jobs" && halt "$name exists on the cluster"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage466/job466.sh >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY RUN PASSES, would send: $cmd"; exit 0; }
    remote "mkdir -p $R/stage466 $R/adni/stage466" || halt "no folder on the cluster"
    for f in files.sha256 $(awk '{print $2}' files.sha256); do
        scp -q -o BatchMode=yes "$f" "$HOST:$R/stage466/$f" && [ "$(remote "sha256sum $R/stage466/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "$f was not copied whole"
    done
    echo $name >> submitted.txt
    out=$(remote "$cmd" 2>&1) || halt "Run:ai refused: $(tail -n 1 <<< "$out" | cut -c1-200)"
    say "sent $name"
fi
[ -n "${DRY:-}" ] && exit 0
fetch() { # FILE under adni, brought back only if no line names a person
    local n; n=$(remote "test -s $R/adni/$1 && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|EPAD[0-9]{3}' $R/adni/$1")
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$1" "back/$(basename "$1")" || { say "not brought back: $1 (${n:-missing})"; return 1; }
}
for ((i = 0; i < 1440; i++)); do
    [ -s back/early.txt ] || { [ -n "$(remote "grep -a ' early: EARLY' $R/adni/logs/$log 2> /dev/null")" ] && fetch stage466/early.txt && say "EARLY is here"; }
    last=$(remote "tail -n 1 $R/adni/logs/$log 2> /dev/null" | tr -d '\000' | cut -c1-300)
    case "$last" in *"JOB DONE"*|*"JOB FAILED"*) say "$last"; break ;; esac; sleep 60
done
for f in stage466/early.txt stage466/result.json stage466/rule.txt logs/$log; do fetch $f; done
say END
