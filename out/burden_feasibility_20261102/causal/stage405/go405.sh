#!/bin/bash
# Stage 405 (rules: RULES.md, frozen): sends the jobs that Natalia approved on 28 Dec 2026, 15:37 GMT ("can we do all 3"), each once.
#   DRY=1 bash go405.sh     every check, nothing copied or sent
#   bash go405.sh           goes on in the background (log: wait.log): the contrastive run F and the autoencoder run G; only after both ended well the reading job
# It never sends a name that is in submitted.txt. Run again after a stop, it goes on with what was not sent yet. Group results come back to back/.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage405
if [ -z "${DRY:-}" ] && [ -z "${INSIDE:-}" ]; then  # a copy in memory, so that a change to this file cannot disturb it
    INSIDE=1 setsid nohup bash -c "$(cat "$S/go405.sh")" go405.sh >> "$S/wait.log" 2>&1 < /dev/null &
    sleep 45; tail -n 12 "$S/wait.log"; echo "it goes on in the background; log: $S/wait.log"; exit 0
fi
cd "$S" || exit 1
source ../stage368/resources.sh
BIG="$NO_A100 $NO_H --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 64G --cpu-memory-limit 128G"  # stage 313's request for the 1 mm whole-brain runs
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || halt "another one is running"
[ -s frozen.sha256 ] && sha256sum -c frozen.sha256 > /dev/null || halt "the rules are not frozen, or changed"
[ -s tested.sha256 ] && sha256sum -c tested.sha256 > /dev/null || halt "a file changed after the rehearsal"
grep -q "^CHECK COPY 405 PASSES" check_copy405.txt || halt "the trainer copy is not checked"
FILES="RULES.md warm.py export405.py read405.py job_train405.sh job_read405.sh"
RUN=adni_n4_192_codebatch_predict0_c512_20k_j3
touch submitted.txt; mkdir -p back
end_of() { remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" | tr -d '\000' | cut -c1-300; }
send() { # NAME LOG RESOURCES SCRIPT...
    local name=$1 log=$2 needs=$3 jobs out cmd there; shift 3
    grep -qxF "$name" submitted.txt && return 0
    jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" || halt "Run:ai does not answer (login expired?), $name is not sent: $(tail -n 1 <<< "$jobs" | cut -c1-160)"
    grep -q "$name " <<< "$jobs" && halt "$name exists on the cluster but is not in submitted.txt"
    there=$(remote "test -e $R/adni/logs/$log && echo there || echo none"); [ "$there" = none ] || halt "$log exists, or the cluster does not answer"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage405/$* >> $D/adni/logs/$log 2>&1\""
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
        [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" back/ || say "not brought back: $f (${n:-missing})"
    done
}
if ! grep -q . submitted.txt; then
    [ "$(remote "test -e $R/stage405 -o -e $R/adni/stage405 && echo there || echo none")" = none ] || halt "the cluster has a stage 405 already, or does not answer"
    [ "$(remote "sha256sum $R/stage90/adni_width.py 2> /dev/null" | cut -c1-12)" = 04369a9e05ec ] || halt "the cluster's stage90/adni_width.py is not 04369a9e05ec"
    # every input the reading job names by checksum, looked at before anything is trained
    bad=$(grep '^check ' job_read405.sh | grep -v 'check \$H/' | sed "s#\$A#$D/adni#; s#\$D#$D#; s#^check ##" | ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "cd $REPO; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done") || halt "the cluster does not answer"
    [ -z "$bad" ] || halt "not the checked files on the cluster: $(echo $bad | cut -c1-300)"
    need="runs/${RUN}_aeenc5_scanonly_s42/report.json runs/${RUN}_aerecon5_scanonly_s42/report.json stage290/exports/${RUN}_aeenc5_scanonly_s42_step16k.npz stage276/exports/${RUN}_aeenc5_scanonly_s42_step20k.npz"
    need="$need stage313/exports/${RUN}_aerecon5_scanonly_s42_step16000.npz stage344/exports/${RUN}_aerecon5_scanonly_s42_step20000.npz stage384/local/people.npz stage384/parts/all_Rc_0_side.npy bank_n4_192/train_t1.npy bank_n4_192/test_flair.npy"
    bad=$(remote "cd $R/adni && for f in $need; do test -s \$f || echo \$f; done; echo checked") || halt "the cluster does not answer"
    [ "$bad" = checked ] || halt "missing on the cluster: $(echo $bad | cut -c1-300)"
    free=$(remote "df -BG --output=avail $R/adni | tail -n 1" | tr -dc 0-9); [ "${free:-0}" -ge 300 ] || halt "only ${free:-?} GB free"
    if [ -z "${DRY:-}" ]; then
        remote "mkdir $R/stage405 $R/adni/stage405" || halt "no folder on the cluster"
        for f in $FILES; do
            scp -q -o BatchMode=yes "$f" "$HOST:$R/stage405/$f" && [ "$(remote "sha256sum $R/stage405/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "$f was not copied whole"
        done
        say "files copied and checked"
    fi
fi
send burden-s405-f stage405_F.log "$BIG" job_train405.sh F
send burden-s405-g stage405_G.log "$BIG" job_train405.sh G
bad=""; for j in F G; do ended stage405_$j.log 96 || bad="$bad $j"; done
for j in F G; do fetch logs/stage405_$j.log; done
[ -z "$bad" ] || halt "training jobs$bad; the reading job is not sent"
send burden-s405-read stage405_read.log "$CPU" job_read405.sh
ended stage405_read.log 24 || { fetch logs/stage405_read.log; halt "the reading job"; }
fetch stage405/{gates,result,join}.json stage405/rule.txt logs/stage405_read.log
say "${DRY:+DRY RUN PASSES. }END"
