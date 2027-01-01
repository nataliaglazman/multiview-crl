#!/bin/bash
# Stage 416 (rules: RULES.md, frozen): sends the jobs that Natalia approved on 28 Dec 2026, 19:15 GMT ("Pilot: 4 parcels, plain and i-Mix"), each once.
#   DRY=1 bash go416.sh     every check, nothing copied or sent
#   bash go416.sh           goes on in the background (log: wait.log): one job with the four plain runs, four jobs with one i-Mix run each; when all have ended, the reading job if at least one arm is whole
# Written by make_go416.py from stage 404's go404.sh. It never sends a name that is in submitted.txt. Run again after a stop, it goes on with what was not sent yet. Group results come back to back/. At most five GPU jobs.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage416
if [ -z "${DRY:-}" ] && [ -z "${INSIDE:-}" ]; then  # a copy in memory, so that a change to this file cannot disturb it
    INSIDE=1 setsid nohup bash -c "$(cat "$S/go416.sh")" go416.sh >> "$S/wait.log" 2>&1 < /dev/null &
    sleep 45; tail -n 12 "$S/wait.log"; echo "it goes on in the background; log: $S/wait.log"; exit 0
fi
cd "$S" || exit 1
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || halt "another one is running"
[ -s frozen.sha256 ] && sha256sum -c frozen.sha256 > /dev/null || halt "the rules are not frozen, or changed"
[ -s tested.sha256 ] && sha256sum -c tested.sha256 > /dev/null || halt "a file changed after the rehearsal"
grep -q "^G1 PASSES" trainer.log && grep -q "^trainer copy $(sha256sum trainer/warm.py | cut -c1-12)," trainer.log || halt "gate G1: the trainer copy is not checked"
FILES="RULES.md trainer/warm.py region416.py curve416.py read416.py job_train416.sh job_read416.sh"
REGIONS='g03 g05 g09 g10'
touch submitted.txt; mkdir -p back
end_of() { remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" | tr -d '\000' | cut -c1-300; }
send() { # NAME LOG RESOURCES SCRIPT...
    local name=$1 log=$2 needs=$3 jobs out cmd there; shift 3
    grep -qxF "$name" submitted.txt && return 0
    [ "$(grep -cE -- '-(l|x-g..)$' submitted.txt)" -lt 5 ] || [[ $name = *-read ]] || halt "the five GPU jobs are used up"
    jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" || halt "Run:ai does not answer (login expired?), $name is not sent: $(tail -n 1 <<< "$jobs" | cut -c1-160)"
    grep -q "$name " <<< "$jobs" && halt "$name exists on the cluster but is not in submitted.txt"
    there=$(remote "test -e $R/adni/logs/$log && echo there || echo none"); [ "$there" = none ] || halt "$log exists, or the cluster does not answer"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage416/$* >> $D/adni/logs/$log 2>&1\""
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
    [ "$(remote "test -e $R/stage416 -o -e $R/adni/stage416 && echo there || echo none")" = none ] || halt "the cluster has a stage 416 already, or does not answer"
    # every file the training job names by checksum, but this stage's own
    for pair in $(grep -oE 'stage[0-9a-z/_]+\.[a-z]+:[0-9a-f]{12}' job_train416.sh | grep -v '^stage416/'); do
        [ "$(remote "sha256sum $R/${pair%%:*} 2> /dev/null" | cut -c1-12)" = "${pair##*:}" ] || halt "the cluster's ${pair%%:*} is not ${pair##*:}"
    done
    bad=$(grep '^check ' job_read416.sh | grep -v 'check \$H/' | sed "s#\$A#$D/adni#; s#\$D#$D#; s#^check ##" | ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "cd $REPO; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done") || halt "the cluster does not answer"
    [ -z "$bad" ] || halt "not the checked files on the cluster: $(echo $bad | cut -c1-300)"
    need="stage330/DONE_cut bank_n4_192/train_t1.npy bank_n4_96/train_t1.npy stage384/local/people.npz stage384/parts/all_Rc_0_T1.npy stage384/parts/all_Rc_0_FLAIR.npy stage384/parts/all_Rc_0_side.npy"
    for g in $REGIONS; do
        run=adni_n4_192_F16_${g}_codebatch_predict0_c32_20k_j3_aeenc_scanonly
        need="$need runs/${run}_s42/report.json"; for s in 42 1 2; do need="$need stage330/exports/${run}_s${s}_step20000.npz"; done
        h=$(grep -oE "\[$g\]=[0-9a-f]{12}" job_train416.sh | cut -d= -f2)
        [ "$(remote "sha256sum $R/adni/runs/${run}_s42/model_20000.pt 2> /dev/null" | cut -c1-12)" = "$h" ] || halt "the saved network of $g is not $h"
    done
    bad=$(remote "cd $R/adni && for f in $need; do test -s \$f || echo \$f; done; echo checked") || halt "the cluster does not answer"
    [ "$bad" = checked ] || halt "missing on the cluster: $(echo $bad | cut -c1-300)"
    say "on the cluster: every named file is the checked one, the four saved networks and the twelve codes of step 20,000 are there"
    [ "$(remote "ls $R/adni/stage330/boxes/GEO16_g{03,05,09,10}_*.npy | wc -l")" = 24 ] || halt "stage 330's cut regions are not all there"
    free=$(remote "df -BG --output=avail $R/adni | tail -n 1" | tr -dc 0-9); [ "${free:-0}" -ge 300 ] || halt "only ${free:-?} GB free"
    say "free disk: $free GB; jobs of the project that Run:ai lists as Running now: $(remote "runai training standard list --project nglazman 2>&1" | awk '$4 == "Running"' | wc -l) (its list can lag)"
    if [ -z "${DRY:-}" ]; then
        remote "mkdir -p $R/stage416/trainer $R/adni/stage416" || halt "no folder on the cluster"
        for f in $FILES; do
            scp -q -o BatchMode=yes "$f" "$HOST:$R/stage416/$f" && [ "$(remote "sha256sum $R/stage416/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "$f was not copied whole"
        done
        say "files copied and checked"
    fi
fi
send burden-s416-l stage416_l.log "$GPU" job_train416.sh L $REGIONS
for g in $REGIONS; do send burden-s416-x-$g stage416_x_$g.log "$GPU" job_train416.sh X $g; done
bad=""; for j in l $(printf 'x_%s ' $REGIONS); do ended stage416_$j.log 96 || bad="$bad $j"; done
for j in l $(printf 'x_%s ' $REGIONS); do fetch logs/stage416_$j.log; done
case "$bad" in "" | " l") ;; *) case "$bad" in *" l"*) halt "training jobs$bad: neither arm is whole; the reading job is not sent" ;; esac ;; esac
[ -z "$bad" ] || say "training jobs$bad failed: that arm is not read, the other is (RULES.md)"
send burden-s416-read stage416_read.log "$CPU" job_read416.sh
ended stage416_read.log 24 || { fetch logs/stage416_read.log; halt "the reading job"; }
fetch stage416/{result,gates,curves,memorise}.json stage416/rule.txt logs/stage416_read.log
say "${DRY:+DRY RUN PASSES. }END"
