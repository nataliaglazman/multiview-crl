#!/bin/bash
# Stage 467 (rules: RULES.md): sends its one job without a GPU, once, after stage 462's own scoring has finished. Reads stage 462's files, changes none.
#   DRY=1 bash go467.sh   every check, nothing copied or sent      bash go467.sh   goes on in the background, log wait.log
set -uo pipefail
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage467
if [ -z "${DRY:-}" ] && [ -z "${INSIDE:-}" ]; then
    INSIDE=1 setsid nohup bash -c "$(cat "$S/go467.sh")" go467.sh >> "$S/wait.log" 2>&1 < /dev/null &
    sleep 5; tail -n 4 "$S/wait.log"; exit 0
fi
cd "$S" || exit 1
source ../stage368/resources.sh
PY=/home/ng24/miniconda3/envs/monai_env/bin/python name=burden-s467-score log=stage467_score.log
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || halt "another one is running"
sha256sum -c --quiet files.sha256 > /dev/null 2>&1 || halt "files.sha256 does not fit the files"
[ -s APPROVED ] && grep -q '^TRIAL 467 PASSES' trial.log || halt "no approval or no rehearsal"
touch submitted.txt; mkdir -p back
if ! grep -qxF $name submitted.txt; then
    say "waiting for stage 462's scoring"
    for ((i = 0; i < 720; i++)); do
        state=$(remote "cd $R/adni/stage462 && if [ -s score/receipt.sha256 ]; then (cd score && sha256sum --quiet -c receipt.sha256) && echo FINISHED; elif grep -aqs 'SCORE FAILED' logs/submit_score.log; then echo FAILED; else echo WAIT; fi" 2> /dev/null | tail -n 1)
        [ "$state" = FINISHED ] && break
        [ "$state" = FAILED ] && halt "stage 462's own scoring failed; nothing sent"
        [ -n "${DRY:-}" ] && { say "DRY: stage 462 is not scored yet, a real start waits here"; break; }
        sleep 60
    done
    ((i < 720)) || halt "stage 462 was not scored after 12 hours"
    bad=$(grep '^check ' job467.sh | sed "s#\$A#$D/adni#; s#\$D#$D#; s#^check ##" | ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "cd $REPO; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done; echo checked") || halt "the cluster does not answer"
    [ "$bad" = checked ] || halt "not the checked files on the cluster: $(echo $bad | cut -c1-300)"
    there=$(remote "test -e $R/stage467 -o -e $R/adni/stage467 -o -e $R/adni/logs/$log && echo there || echo none"); [ "$there" = none ] || halt "the cluster has a stage 467 already, or does not answer"
    jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" || halt "Run:ai does not answer (login expired?)"
    grep -q "$name " <<< "$jobs" && halt "$name exists on the cluster"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 10 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage467/job467.sh >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY RUN PASSES, would send: $cmd"; exit 0; }
    remote "mkdir -p $R/stage467 $R/adni/stage467" || halt "no folder on the cluster"
    for f in files.sha256 $(awk '{print $2}' files.sha256); do
        scp -q -o BatchMode=yes "$f" "$HOST:$R/stage467/$f" && [ "$(remote "sha256sum $R/stage467/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "$f was not copied whole"
    done
    echo $name >> submitted.txt
    out=$(remote "$cmd" 2>&1) || halt "Run:ai refused: $(tail -n 1 <<< "$out" | cut -c1-200)"
    say "sent $name"
fi
for ((i = 0; i < 720; i++)); do
    last=$(remote "tail -n 1 $R/adni/logs/$log 2> /dev/null" | tr -d '\000' | cut -c1-400)
    case "$last" in *"JOB DONE"*) say "$last"; break ;; *"JOB FAILED"*) halt "$last" ;; esac; sleep 45
done
for f in result.json result.txt groups.npz recount.txt receipt.sha256; do
    n=$(remote "test -s $R/adni/stage467/score/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage467/score/$f")
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/stage467/score/$f" "back/$f" || halt "not brought back: $f"
done
(cd back && sha256sum --quiet -c receipt.sha256) || halt "the results did not arrive whole"
"$PY" recount467.py back > back/recount_here.txt && cmp -s back/recount.txt back/recount_here.txt || halt "the second program disagrees here"
say "$(tail -n 1 back/recount_here.txt)"
say END
