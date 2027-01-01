#!/bin/bash
# Stage 403 (rules: RULES.md, frozen): sends the jobs that Natalia approved on 28 Dec 2026, 15:37 GMT ("can we do all 3"), each once.
#   DRY=1 bash go403.sh     every check, nothing copied or sent
#   bash go403.sh           goes on in the background (log: wait.log): four contrastive and four autoencoder training jobs (four regions a job); only after all eight ended well the reading job
# It never sends a name that is in submitted.txt. Run again after a stop, it goes on with what was not sent yet. Group results come back to back/.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage403
if [ -z "${DRY:-}" ] && [ -z "${INSIDE:-}" ]; then  # a copy in memory, so that a change to this file cannot disturb it
    INSIDE=1 setsid nohup bash -c "$(cat "$S/go403.sh")" go403.sh >> "$S/wait.log" 2>&1 < /dev/null &
    sleep 45; tail -n 12 "$S/wait.log"; echo "it goes on in the background; log: $S/wait.log"; exit 0
fi
cd "$S" || exit 1
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || halt "another one is running"
[ -s frozen.sha256 ] && sha256sum -c frozen.sha256 > /dev/null || halt "the rules are not frozen, or changed"
[ -s tested.sha256 ] && sha256sum -c tested.sha256 > /dev/null || halt "a file changed after the rehearsal"
FILES="RULES.md curve403.py read403.py job_c403.sh job_a403.sh job_read403.sh"
touch submitted.txt; mkdir -p back
end_of() { remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" | tr -d '\000' | cut -c1-300; }
send() { # NAME LOG RESOURCES SCRIPT...
    local name=$1 log=$2 needs=$3 jobs out cmd there; shift 3
    grep -qxF "$name" submitted.txt && return 0
    jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" || halt "Run:ai does not answer (login expired?), $name is not sent: $(tail -n 1 <<< "$jobs" | cut -c1-160)"
    grep -q "$name " <<< "$jobs" && halt "$name exists on the cluster but is not in submitted.txt"
    there=$(remote "test -e $R/adni/logs/$log && echo there || echo none"); [ "$there" = none ] || halt "$log exists, or the cluster does not answer"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage403/$* >> $D/adni/logs/$log 2>&1\""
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
    [ "$(remote "test -e $R/stage403 -o -e $R/adni/stage403 && echo there || echo none")" = none ] || halt "the cluster has a stage 403 already, or does not answer"
    for pair in stage330/window330.py:4ae52d88c660 stage330/maps330.npz:2b634e72aabc stage301/warm.py:74919e5963e4 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe \
        stage228/export228.py:e39d2e2c8bc3 stage352/regions352.py:eb1bd3d5bdab stage352/curve352.py:ee7f90a0f50d; do
        [ "$(remote "sha256sum $R/${pair%%:*} 2> /dev/null" | cut -c1-12)" = "${pair##*:}" ] || halt "the cluster's ${pair%%:*} is not ${pair##*:}"
    done
    # every input the reading job names by checksum, looked at before anything is trained
    bad=$(grep '^check ' job_read403.sh | grep -v 'check \$H/' | sed "s#\$A#$D/adni#; s#\$D#$D#; s#^check ##" | ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "cd $REPO; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done") || halt "the cluster does not answer"
    [ -z "$bad" ] || halt "not the checked files on the cluster: $(echo $bad | cut -c1-300)"
    [ "$(remote "ls $R/adni/stage330/boxes/GEO16_*.npy | wc -l")" = 96 ] && [ "$(remote "test -e $R/adni/stage330/DONE_cut && echo y")" = y ] || halt "stage 330's regions are not all there"
    [ "$(remote "ls $R/adni/runs/adni_n4_192_F16_g??_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42/report.json $R/adni/stage330/curves/F16_g??_s42.json | wc -l")" = 32 ] || halt "stage 330's reports or curves of seed 42 are not all there"
    [ "$(remote "ls $R/adni/stage384/local/people.npz $R/adni/stage384/parts/all_{Rc,Ra,Rc+Rc}_0_{T1,FLAIR,side}.npy | wc -l")" = 10 ] || halt "stage 384's people or readings are not there"
    free=$(remote "df -BG --output=avail $R/adni | tail -n 1" | tr -dc 0-9); [ "${free:-0}" -ge 500 ] || halt "only ${free:-?} GB free"
    if [ -z "${DRY:-}" ]; then
        remote "mkdir $R/stage403 $R/adni/stage403" || halt "no folder on the cluster"
        for f in $FILES; do
            scp -q -o BatchMode=yes "$f" "$HOST:$R/stage403/$f" && [ "$(remote "sha256sum $R/stage403/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "$f was not copied whole"
        done
        say "files copied and checked"
    fi
fi
for k in 0 1 2 3; do
    g=$(printf ' g%02d' $(seq $((4 * k)) $((4 * k + 3))))
    send burden-s403-c-$k stage403_c_$k.log "$GPU" job_c403.sh F16 42 $g
    send burden-s403-a-$k stage403_a_$k.log "$GPU" job_a403.sh 42 $g
done
bad=""; for j in c_0 c_1 c_2 c_3 a_0 a_1 a_2 a_3; do ended stage403_$j.log 96 || bad="$bad $j"; done
[ -z "$bad" ] || { for j in $bad; do fetch logs/stage403_$j.log; done; halt "training jobs$bad; the reading job is not sent"; }
for j in c_0 c_1 c_2 c_3 a_0 a_1 a_2 a_3; do fetch logs/stage403_$j.log; done
send burden-s403-read stage403_read.log "$CPU" job_read403.sh
ended stage403_read.log 24 || { fetch logs/stage403_read.log; halt "the reading job"; }
fetch stage403/{gates,result,join}.json stage403/rule.txt logs/stage403_read.log
say "${DRY:+DRY RUN PASSES. }END"
