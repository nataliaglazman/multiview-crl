#!/bin/bash
# Stage 426 (rules: RULES.md, frozen): sends the jobs that Natalia approved on 29 Dec 2026, 07:57:43 GMT ("Try both on 4 parcels"), each once. It refuses to send anything unless the file APPROVED is in this folder.
#   DRY=1 bash go426.sh     every check, nothing copied or sent
#   bash go426.sh           goes on in the background (log: wait.log): the job with the four networks of arm S at once; the job of arm T as soon as the file APPROVED_13H is here (AMENDMENT.md);
#                           when both have ended, or S has and the file DROPPED_T is here, the reading job if at least one arm is whole
# From stage 416's go416.sh. It never sends a name that is in submitted.txt. Run again after a stop, it goes on with what was not sent yet. Group results come back to back/. Two GPU jobs, one without a GPU.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage426
if [ -z "${DRY:-}" ] && [ -z "${INSIDE:-}" ]; then  # a copy in memory, so that a change to this file cannot disturb it
    INSIDE=1 setsid nohup bash -c "$(cat "$S/go426.sh")" go426.sh >> "$S/wait.log" 2>&1 < /dev/null &
    sleep 45; tail -n 12 "$S/wait.log"; echo "it goes on in the background; log: $S/wait.log"; exit 0
fi
cd "$S" || exit 1
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || halt "another one is running"
[ -s frozen.sha256 ] && sha256sum -c frozen.sha256 > /dev/null || halt "the rules are not frozen, or changed"
[ -s tested.sha256 ] && sha256sum -c tested.sha256 > /dev/null || halt "a file changed after the rehearsal"
grep -q "^G1 PASSES" trainer.log && grep -q "^MOCK 426 END" mock.log && grep -q "^TRIAL 426 END" trial.log || halt "a rehearsal is missing"
[ -s amendment.sha256 ] && sha256sum -c amendment.sha256 > /dev/null || halt "the amendment is not frozen, or changed"
sha256sum -c --quiet files.sha256 > /dev/null 2>&1 || halt "files.sha256 does not fit the files"
[ -s APPROVED ] || [ -n "${DRY:-}" ] || halt "no file APPROVED: nothing is sent"
FILES="files.sha256 $(awk '{print $2}' files.sha256)"
REGIONS='g03 g05 g09 g10'
touch submitted.txt; mkdir -p back
end_of() { remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" | tr -d '\000' | cut -c1-300; }
send() { # NAME LOG RESOURCES SCRIPT...
    local name=$1 log=$2 needs=$3 jobs out cmd there; shift 3
    grep -qxF "$name" submitted.txt && return 0
    [[ $name != *-t ]] || [ -s APPROVED_13H ] || [ -n "${DRY:-}" ] || halt "no file APPROVED_13H: arm T is not sent"
    [ "$(grep -cE -- '-(s|t)$' submitted.txt)" -lt 2 ] || [[ $name = *-read ]] || halt "the two GPU jobs are used up"
    jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" || halt "Run:ai does not answer (login expired?), $name is not sent: $(tail -n 1 <<< "$jobs" | cut -c1-160)"
    grep -q "$name " <<< "$jobs" && halt "$name exists on the cluster but is not in submitted.txt"
    there=$(remote "test -e $R/adni/logs/$log && echo there || echo none"); [ "$there" = none ] || halt "$log exists, or the cluster does not answer"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage426/$* >> $D/adni/logs/$log 2>&1\""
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
    [ "$(remote "test -e $R/stage426 -o -e $R/adni/stage426 && echo there || echo none")" = none ] || halt "the cluster has a stage 426 already, or does not answer"
    # every file the training job names by checksum, but this stage's own
    for pair in $(grep -oE 'stage[0-9a-z/_]+\.[a-z]+:[0-9a-f]{12}' job_train426.sh | grep -v '^stage426/'); do
        [ "$(remote "sha256sum $R/${pair%%:*} 2> /dev/null" | cut -c1-12)" = "${pair##*:}" ] || halt "the cluster's ${pair%%:*} is not ${pair##*:}"
    done
    bad=$(grep '^check ' job_read426.sh | grep -v 'check \$H/' | sed "s#\$A#$D/adni#; s#\$D#$D#; s#^check ##" | ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "cd $REPO; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done") || halt "the cluster does not answer"
    [ -z "$bad" ] || halt "not the checked files on the cluster: $(echo $bad | cut -c1-300)"
    need="stage330/DONE_cut bank_n4_192/train_t1.npy bank_n4_96/train_t1.npy stage384/local/people.npz stage384/parts/all_Rc_0_T1.npy stage384/parts/all_Rc_0_FLAIR.npy stage384/parts/all_Rc_0_side.npy stage418q/local/own.npz stage384/bias/Rc_0_side.npz"
    for g in $REGIONS; do
        run=adni_n4_192_F16_${g}_codebatch_predict0_c32_20k_j3_aeenc_scanonly
        need="$need runs/${run}_s42/report.json"; for s in 42 1 2; do need="$need stage330/exports/${run}_s${s}_step20000.npz"; done
    done
    bad=$(remote "cd $R/adni && for f in $need; do test -s \$f || echo \$f; done; echo checked") || halt "the cluster does not answer"
    [ "$bad" = checked ] || halt "missing on the cluster: $(echo $bad | cut -c1-300)"
    say "on the cluster: every named file is the checked one, the twelve codes of step 20,000 are there"
    [ "$(remote "ls $R/adni/stage330/boxes/GEO16_g{03,05,09,10}_*.npy | wc -l")" = 24 ] || halt "stage 330's cut regions are not all there"
    free=$(remote "df -BG --output=avail $R/adni | tail -n 1" | tr -dc 0-9); [ "${free:-0}" -ge 300 ] || halt "only ${free:-?} GB free"
    say "free disk: $free GB; jobs of the project that Run:ai lists as Running now: $(remote "runai training standard list --project nglazman 2>&1" | awk '$4 == "Running"' | wc -l) (its list can lag)"
    if [ -z "${DRY:-}" ]; then
        remote "mkdir -p $R/stage426/trainer $R/adni/stage426" || halt "no folder on the cluster"
        for f in $FILES; do
            scp -q -o BatchMode=yes "$f" "$HOST:$R/stage426/$f" && [ "$(remote "sha256sum $R/stage426/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "$f was not copied whole"
        done
        say "files copied and checked"
    fi
fi
send burden-s426-s stage426_s.log "$GPU" job_train426.sh S
arms="s t"
if ! grep -qx burden-s426-t submitted.txt && [ -z "${DRY:-}" ]; then
    say "arm T waits for the file APPROVED_13H or DROPPED_T"
    until [ -s APPROVED_13H ] || [ -s DROPPED_T ]; do sleep 60; done
    [ -s APPROVED_13H ] && [ -s DROPPED_T ] && halt "both APPROVED_13H and DROPPED_T are here"
    [ -s DROPPED_T ] && { arms=s; say "arm T is dropped for its cost (AMENDMENT.md)"; }
fi
[ "$arms" = s ] || send burden-s426-t stage426_t.log "$GPU" job_train426.sh T
bad=""; for j in $arms; do ended stage426_$j.log 96 || bad="$bad $j"; done
for j in $arms; do fetch logs/stage426_$j.log; done
[ "$bad" != " $arms" ] || halt "no arm is whole; the reading job is not sent"
[ -z "$bad" ] || say "training job$bad failed: that arm is not read, the other is (RULES.md)"
send burden-s426-read stage426_read.log "$CPU" job_read426.sh
ended stage426_read.log 24 || { fetch logs/stage426_read.log; halt "the reading job"; }
fetch stage426/{result,gates,curves,memorise}.json stage426/rule.txt logs/stage426_read.log
say "${DRY:+DRY RUN PASSES. }END"
