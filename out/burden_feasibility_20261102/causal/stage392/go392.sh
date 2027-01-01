#!/bin/bash
# Stage 392 (rules: NOTES.md, rules_frozen.md): sends the jobs that Natalia approved on 28 Dec 2026, each once. To be run by whoever holds that approval.
#   DRY=1 bash go392.sh     every check, nothing copied or sent
#   bash go392.sh           goes on in the background (log: wait.log): the check job; only after the word TRAIN the four training jobs; only after all four ended well the reading job
# It never sends a name that is in submitted.txt. Run again after a stop, it goes on with what was not sent yet. Group results come back to back/.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage392
if [ -z "${DRY:-}" ] && [ -z "${INSIDE:-}" ]; then  # a copy in memory, so that a change to this file cannot disturb it
    INSIDE=1 setsid nohup bash -c "$(cat "$S/go392.sh")" go392.sh >> "$S/wait.log" 2>&1 < /dev/null &
    sleep 45; tail -n 5 "$S/wait.log"; echo "it goes on in the background; log: $S/wait.log"; exit 0
fi
cd "$S" || exit 1
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || halt "another one is running"
[ -s rules.sha256 ] && sha256sum -c rules.sha256 > /dev/null || halt "the rules are not frozen, or changed"
[ -s tested.sha256 ] && sha256sum -c tested.sha256 > /dev/null || halt "a file changed after the rehearsal"
FILES="rules_frozen.md peel392.py read392.py recount392.py trainer/warm.py job_check392.sh job_train392.sh job_read392.sh"
touch submitted.txt; mkdir -p back
end_of() { remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" | tr -d '\000' | cut -c1-300; }
send() { # NAME LOG RESOURCES SCRIPT...
    local name=$1 log=$2 needs=$3 jobs out cmd there; shift 3
    grep -qxF "$name" submitted.txt && return 0
    jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" || halt "Run:ai does not answer (login expired?), $name is not sent: $(tail -n 1 <<< "$jobs" | cut -c1-160)"
    grep -q "$name " <<< "$jobs" && halt "$name exists on the cluster but is not in submitted.txt"
    there=$(remote "test -e $R/adni/logs/$log && echo there || echo none"); [ "$there" = none ] || halt "$log exists, or the cluster does not answer"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage392/$* >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would send: $cmd"; return 0; }
    echo "$name" >> submitted.txt
    out=$(remote "$cmd" 2>&1) || halt "Run:ai refused $name: $(tail -n 1 <<< "$out" | cut -c1-200)"
    say "sent $name"
}
ended() { # LOG HOURS: waits for the job's own last line
    [ -n "${DRY:-}" ] && return 0
    local n last
    for ((n = 0; n < $2 * 120; n++)); do
        last=$(end_of "$1")
        case "$last" in *"JOB DONE"*) say "$last"; return 0 ;; *"JOB FAILED"*) say "$last"; return 1 ;; esac
        sleep 30
    done
    say "$1: no end after $2 hours"; return 1
}
fetch() { # FILES under adni, group results only
    local f n
    [ -n "${DRY:-}" ] && return 0
    for f in "$@"; do
        n=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
        [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" back/ || say "not brought back: $f (${n:-missing})"
    done
}
if ! grep -q . submitted.txt; then
    [ "$(remote "test -e $R/stage392 -o -e $R/adni/stage392 && echo there || echo none")" = none ] || halt "the cluster has a stage 392 already, or does not answer"
    for pair in stage330/window330.py:4ae52d88c660 stage330/maps330.npz:2b634e72aabc stage330/curve330.py:4159b12bc8f7 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 \
        stage90/adni_width.py:04369a9e05ec stage384/read384.py:$(sha256sum ../stage384/read384.py | cut -c1-12) stage384/recount384.py:$(sha256sum ../stage384/recount384.py | cut -c1-12) adni/stage330/joined/F16_s42.npz:8e14e1679c13; do
        [ "$(remote "sha256sum $R/${pair%%:*} 2> /dev/null" | cut -c1-12)" = "${pair##*:}" ] || halt "the cluster's ${pair%%:*} is not ${pair##*:}"
    done
    [ "$(remote "ls $R/adni/stage330/boxes/GEO16_*.npy | wc -l")" = 96 ] || halt "stage 330's regions are not all there"
    free=$(remote "df -BG --output=avail $R/adni | tail -n 1" | tr -dc 0-9); [ "${free:-0}" -ge 1000 ] || halt "only ${free:-?} GB free"
    if [ -z "${DRY:-}" ]; then
        remote "mkdir $R/stage392 $R/stage392/trainer $R/adni/stage392" || halt "no folder on the cluster"
        for f in $FILES; do
            scp -q -o BatchMode=yes "$f" "$HOST:$R/stage392/$f" && [ "$(remote "sha256sum $R/stage392/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "$f was not copied whole"
        done
        say "files copied and checked"
    fi
fi
send burden-s392-check stage392_check.log "$CPU" job_check392.sh
ended stage392_check.log 12 || { fetch logs/stage392_check.log stage392/logs/leftovers.log; halt "the check job"; }
fetch stage392/check.json stage392/logs/leftovers.log
if [ -z "${DRY:-}" ]; then
    case "$(end_of stage392_check.log)" in *"JOB DONE check: TRAIN"*) say "the check says TRAIN" ;; *) say "the check says STOP: nothing more is sent. END"; exit 0 ;; esac
fi
for k in 0 1 2 3; do send burden-s392-train-$k stage392_train_$k.log "$GPU" job_train392.sh F16 1 $(printf ' g%02d' $(seq $((4 * k)) $((4 * k + 3)))); done
bad=""; for k in 0 1 2 3; do ended stage392_train_$k.log 72 || bad="$bad $k"; done
[ -z "$bad" ] || { for k in $bad; do fetch logs/stage392_train_$k.log; done; halt "training jobs$bad; the reading job is not sent"; }
for i in $(seq 0 15); do fetch "stage392/curves/F16_g$(printf %02d $i)_s1.json"; done
send burden-s392-read stage392_read.log "$CPU" job_read392.sh
ended stage392_read.log 24 || { fetch logs/stage392_read.log; halt "the reading job"; }
fetch stage392/{gates,result,again}.json stage392/rule.txt logs/stage392_read.log
say "${DRY:+DRY RUN PASSES. }END"
