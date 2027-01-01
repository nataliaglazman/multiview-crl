#!/bin/bash
# Stage 457 (rules: RULES.md): sends its one job without a GPU, once. Refuses without the file APPROVED (Natalia's own words).
#   DRY=1 bash go457.sh    every check, nothing copied or sent        bash go457.sh    goes on in the background, log wait.log
# It first waits (up to 72 hours) until stage 427 has its three networks exported and has sent its own scoring job; reads that stage's files, changes none. If anything is not as expected it sends nothing. From stage 454's go454.sh.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage457
if [ -z "${DRY:-}" ] && [ -z "${INSIDE:-}" ]; then
    INSIDE=1 setsid nohup bash -c "$(cat "$S/go457.sh")" go457.sh >> "$S/wait.log" 2>&1 < /dev/null &
    sleep 40; tail -n 8 "$S/wait.log"; exit 0
fi
cd "$S" || exit 1
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || halt "another one is running"
sha256sum -c --quiet files.sha256 > /dev/null 2>&1 || halt "files.sha256 does not fit the files"
grep -q "^TRIAL 457 END" trial.log || halt "the rehearsal is missing"
for f in APPROVED; do [ -s $f ] || { [ -n "${DRY:-}" ] && say "DRY: $f is not there yet, a real start would stop"; } || halt "no file $f: nothing is sent"; done
name=burden-s457-read log=stage457_read.log; touch submitted.txt; mkdir -p back
if ! grep -qxF $name submitted.txt; then
    B=stage427/exports/adni_n4_192_codebatch_predict0_own256share_c512_20k_j3_aerecon5_scanonly_s
    REF=stage330/exports/adni_n4_192_F16_g00_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42_step20000.npz
    say "waiting for stage 427"
    for ((i = 0; i < 864; i++)); do
        grep -q 'WATCHER STOPS' ../stage427/watch2.log && halt "stage 427's own watcher stopped: $(grep 'WATCHER STOPS' ../stage427/watch2.log | tail -n 1 | cut -c1-200)"
        if grep -qxF burden-s427b-compare ../stage427/submitted.txt; then
            ends=$(remote "for s in 42 1 2; do tail -n 1 $R/adni/logs/stage427b_s\$s.log; ls $R/adni/${B}\${s}_step20000.npz; done 2> /dev/null" < /dev/null | tr -d '\000')
            [ "$(grep -c 'JOB DONE' <<< "$ends")" = 3 ] && [ "$(grep -c '_step20000.npz$' <<< "$ends")" = 3 ] && break
        fi
        [ -n "${DRY:-}" ] && { say "DRY: stage 427 is not ready yet, a real start would wait here"; break; }
        sleep 300
    done
    ((i < 864)) || halt "stage 427 was not ready after 72 hours"
    if [ -z "${DRY:-}" ]; then
        fits=$(ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "python3 - $R/adni $REF ${B}42_step20000.npz ${B}1_step20000.npz ${B}2_step20000.npz" < check457.py 2>&1 | tail -n 1 | cut -c1-500)
        [ "$fits" = "EXPORTS FIT" ] || halt "$fits"
        say "stage 427 is ready: its networks are exported, its scoring job is sent, the exports fit"
    fi
    bad=$(grep '^check ' job457.sh | sed "s#\$A#$D/adni#; s#\$D#$D#; s#^check ##" | ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "cd $REPO; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done; echo checked") || halt "the cluster does not answer"
    [ "$bad" = checked ] || halt "not the checked files on the cluster: $(echo $bad | cut -c1-300)"
    n=$(ssh -o BatchMode=yes "$HOST" "cd $R/adni && sha256sum -c --quiet - && echo whole" < inputs.sha256 2>&1 | tail -n 1); [ "$n" = whole ] || halt "a saved code or reading changed on the cluster"
    there=$(remote "test -e $R/stage457 -o -e $R/adni/stage457 -o -e $R/adni/logs/$log && echo there || echo none"); [ "$there" = none ] || halt "the cluster has a stage 457 already, or does not answer"
    jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" || halt "Run:ai does not answer (login expired?)"
    grep -q "$name " <<< "$jobs" && halt "$name exists on the cluster"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage457/job457.sh >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY RUN PASSES, would send: $cmd"; exit 0; }
    remote "mkdir -p $R/stage457 $R/adni/stage457" || halt "no folder on the cluster"
    for f in files.sha256 $(awk '{print $2}' files.sha256); do
        scp -q -o BatchMode=yes "$f" "$HOST:$R/stage457/$f" && [ "$(remote "sha256sum $R/stage457/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "$f was not copied whole"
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
for f in stage457/result.json stage457/rule.txt logs/$log; do
    n=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "back/$(basename "$f")" || say "not brought back: $f (${n:-missing})"
done
say END
