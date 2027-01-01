#!/bin/bash
# Stage 404 (rules: RULES.md, frozen): sends the jobs that Natalia approved on 28 Dec 2026, 15:37 GMT ("can we do all 3"), each once.
#   DRY=1 bash go404.sh     every check, nothing copied or sent
#   bash go404.sh           goes on in the background (log: wait.log): four tuning runs, the choice, and, only if the choice is not A, three final runs and the reading job
# It never sends a name that is in submitted.txt. Run again after a stop, it goes on with what was not sent yet. Group results come back to back/. At most seven GPU runs.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage404
if [ -z "${DRY:-}" ] && [ -z "${INSIDE:-}" ]; then  # a copy in memory, so that a change to this file cannot disturb it
    INSIDE=1 setsid nohup bash -c "$(cat "$S/go404.sh")" go404.sh >> "$S/wait.log" 2>&1 < /dev/null &
    sleep 45; tail -n 12 "$S/wait.log"; echo "it goes on in the background; log: $S/wait.log"; exit 0
fi
cd "$S" || exit 1
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || halt "another one is running"
[ -s frozen.sha256 ] && sha256sum -c frozen.sha256 > /dev/null || halt "the rules are not frozen, or changed"
[ -s tested.sha256 ] && sha256sum -c tested.sha256 > /dev/null || halt "a file changed after the rehearsal"
grep -q "^CHECK COPY 404 PASSES" check_copy404.txt || halt "gate G1: the trainer copy is not checked"
FILES="RULES.md warm.py whole404.py tune404.py read404.py job_train404.sh job_cpu404.sh job_read404.sh"
S_RUN=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly
touch submitted.txt; mkdir -p back
end_of() { remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" | tr -d '\000' | cut -c1-300; }
send() { # NAME LOG RESOURCES SCRIPT...
    local name=$1 log=$2 needs=$3 jobs out cmd there; shift 3
    grep -qxF "$name" submitted.txt && return 0
    [ "$(grep -cE -- '-(tune|final)-' submitted.txt)" -lt 7 ] || [[ $name != *-tune-* && $name != *-final-* ]] || halt "the seven GPU runs are used up"
    jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" || halt "Run:ai does not answer (login expired?), $name is not sent: $(tail -n 1 <<< "$jobs" | cut -c1-160)"
    grep -q "$name " <<< "$jobs" && halt "$name exists on the cluster but is not in submitted.txt"
    there=$(remote "test -e $R/adni/logs/$log && echo there || echo none"); [ "$there" = none ] || halt "$log exists, or the cluster does not answer"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage404/$* >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would send: $cmd"; return 0; }
    echo "$name" >> submitted.txt
    out=$(remote "$cmd" 2>&1) || halt "Run:ai refused $name: $(tail -n 1 <<< "$out" | cut -c1-200)"
    say "sent $name"
}
ended() { # LOG HOURS: waits for the job's own last line
    [ -n "${DRY:-}" ] && return 0
    local n last
    for ((n = 0; n < $2 * 60; n++)); do
        last=$(end_of "$1")
        case "$last" in *"JOB DONE"*) say "$last"; return 0 ;; *"JOB FAILED"*) say "$last"; return 1 ;; esac
        sleep 60
    done
    say "$1: no end after $2 hours"; return 1
}
fetch() { # FILES under adni, group results only
    local f n
    [ -n "${DRY:-}" ] && return 0
    for f in "$@"; do
        n=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
        [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "back/$(basename "$f")" || say "not brought back: $f (${n:-missing})"
    done
}
if ! grep -q . submitted.txt; then
    [ "$(remote "test -e $R/stage404 -o -e $R/adni/stage404 && echo there || echo none")" = none ] || halt "the cluster has a stage 404 already, or does not answer"
    # every file the three job scripts name by checksum, but this stage's own
    for j in job_train404.sh job_cpu404.sh; do
        for pair in $(grep -oE '(stage[0-9a-z/_]+|adni/[0-9a-z/_]+)\.[a-z]+:[0-9a-f]{12}' $j | grep -v '^stage404/'); do
            [ "$(remote "sha256sum $R/${pair%%:*} 2> /dev/null" | cut -c1-12)" = "${pair##*:}" ] || halt "the cluster's ${pair%%:*} is not ${pair##*:}"
        done
    done
    bad=$(grep '^check ' job_read404.sh | grep -v 'check \$H/' | sed "s#\$A#$D/adni#; s#\$D#$D#; s#^check ##" | ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "cd $REPO; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done") || halt "the cluster does not answer"
    [ -z "$bad" ] || halt "not the checked files on the cluster: $(echo $bad | cut -c1-300)"
    need="stage353/s353_tune/train_ids.npy stage353/s353_tune/val_t1.npy stage353/s353_tune/test_flair.npy bank_n4_96/train_t1.npy stage384/local/people.npz"
    for s in 42 1 2; do need="$need runs/${S_RUN}_s$s/report.json stage333/exports/${S_RUN}_s${s}_step20000.npz stage353/exports/final_s${s}_40000.npz"; done
    bad=$(remote "cd $R/adni && for f in $need; do test -s \$f || echo \$f; done; echo checked") || halt "the cluster does not answer"
    [ "$bad" = checked ] || halt "missing on the cluster: $(echo $bad | cut -c1-300)"
    [ "$(remote "python3 -c \"import json; print(json.load(open('$R/adni/stage353/s353_tune/bank_meta.json'))['parts'])\"")" = "{'train': 941, 'val': 120, 'test': 60}" ] || halt "the tuning scans are not stage 353's 941 + 120 + 60"
    free=$(remote "df -BG --output=avail $R/adni | tail -n 1" | tr -dc 0-9); [ "${free:-0}" -ge 300 ] || halt "only ${free:-?} GB free"
    if [ -z "${DRY:-}" ]; then
        remote "mkdir $R/stage404 $R/adni/stage404" || halt "no folder on the cluster"
        for f in $FILES; do
            scp -q -o BatchMode=yes "$f" "$HOST:$R/stage404/$f" && [ "$(remote "sha256sum $R/stage404/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "$f was not copied whole"
        done
        say "files copied and checked"
    fi
fi
# round 1
for x in a b c d; do send burden-s404-tune-$x stage404_tune_$x.log "$GPU" job_train404.sh tune ${x^^} 42; done
bad=""; for x in a b c d; do ended stage404_tune_$x.log 48 || bad="$bad $x"; done
for x in a b c d; do fetch logs/stage404_tune_$x.log; done
[ -z "$bad" ] || halt "tuning runs$bad; nothing is chosen"
send burden-s404-choose stage404_choose.log "$CPU" job_cpu404.sh
ended stage404_choose.log 12 || { fetch logs/stage404_choose.log; halt "the choice"; }
fetch logs/stage404_choose.log stage404/choice.json stage404/CHOICE $(printf 'stage404/curves/tune_%s.json ' A B C D)
if [ -n "${DRY:-}" ]; then choice=B; else choice=$(tr -dc ABCD < back/CHOICE | cut -c1); fi
case "$choice" in
    A) say "set-up A (today's) is chosen: no final run is trained. Tuning gives contrastive nothing here. END"; exit 0 ;;
    B | C | D) say "set-up $choice is chosen" ;;
    *) halt "no choice came back" ;;
esac
# round 2
for s in 42 1 2; do send burden-s404-final-s$s stage404_final_s$s.log "$GPU" job_train404.sh final $choice $s; done
bad=""; for s in 42 1 2; do ended stage404_final_s$s.log 48 || bad="$bad $s"; done
for s in 42 1 2; do fetch logs/stage404_final_s$s.log; done
[ -z "$bad" ] || halt "final runs$bad; nothing is read"
send burden-s404-read stage404_read.log "$CPU" job_read404.sh
ended stage404_read.log 24 || { fetch logs/stage404_read.log; halt "the reading job"; }
fetch stage404/{result,join}.json stage404/rule.txt logs/stage404_read.log
say "${DRY:+DRY RUN PASSES. }END"
