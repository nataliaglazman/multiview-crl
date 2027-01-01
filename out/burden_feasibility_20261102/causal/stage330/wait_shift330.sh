#!/bin/bash
# Stage 330's shift check: its watcher, started from memory by submit_shift330.sh: bash -c "$(cat wait_shift330.sh)" wait_shift330.sh.
# As wait330.sh: submits the four training jobs, then the scoring once all 16 regions have their mark, copies the aggregates
# back to shift/ (each checked for subject IDs) and reads the rules. What it submits is noted in submitted_shift.txt, so it can be
# started again. A job that says it failed stops the watcher; the other jobs go on. Its jobs' logs are named stage330shift_*,
# so the second round's watcher does not see them.
#   S330_SHOW=1 bash wait_shift330.sh      prints the submissions and stops
set -uo pipefail
S=${S330_HOME:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage330}  # a test sets S330_HOME
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
HOST=aicheadnode REPO=${S330_REPO:-/nfs/home/nglazman/crl-2/multiview-crl} D=out/burden_feasibility_20261102
R=$REPO/$D POLL=${S330_POLL:-300}
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
NO_H="--exclude-node h1 --exclude-node h2 --exclude-node h3"
NO_A100="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d"
CPU="$NO_H --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G"
GPU="$NO_A100 $NO_H --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 48G --cpu-memory-limit 96G"
submit() {  # NAME LOG RESOURCES SCRIPT...: once, however often the watcher starts; tries for 12 hours if Run:ai refuses
    local name=$1 log=$2 needs=$3 try out
    shift 3
    local cmd="cd $REPO && bash $D/stage330/$* >> $D/adni/logs/$log 2>&1"
    local full="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
    [ -n "${S330_SHOW:-}" ] && { echo "$full"; return 0; }
    grep -qxF "$name" "$S/submitted_shift.txt" 2> /dev/null && return 0
    for try in $(seq 72); do
        out=$(remote "$full" 2>&1) && { echo "$name" >> "$S/submitted_shift.txt"; say "submitted $name"; return 0; }
        grep -qi 'already exists' <<< "$out" && { echo "$name" >> "$S/submitted_shift.txt"; say "$name was already submitted"; return 0; }
        say "could not submit $name ($(tail -n 1 <<< "$out" | cut -c1-160)); again in ten minutes"
        sleep $((2 * POLL))
    done
    say "could not submit $name in 12 hours"
    exit 1
}
train_all() { while read -r name regions <&3; do submit "$name" "stage330shift_${name##*-}.log" "$GPU" job_shift.sh 42 $regions; done 3<<< "$JOBS"; }
JOBS=$(for a in 0 4 8 12; do printf 'burden-s330-shift-%02d%s\n' $((a / 4)) "$(printf ' g%02d' $(seq $a $((a + 3))))"; done)
RUNS=16
if [ -n "${S330_SHOW:-}" ]; then
    train_all
    submit burden-s330-shiftscore stage330shift_score.log "$CPU" job_shift_score.sh
    exit 0
fi
ended() {  # LOG: waits until the job's own last line says how it ended
    local last
    while true; do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" | cut -c1-200)
        case "$last" in *"JOB DONE"*) return 0 ;; *"JOB FAILED"*) say "$last"; return 1 ;; esac
        sleep $((POLL / 5 + 1))
    done
}
train_all
marks=$(printf 'DONE_g%02d_s42\n' $(seq 0 15))
seen=""
while true; do
    state=$(remote "cd $R/adni && ls stage330/shift/stage305 2> /dev/null | grep '^DONE_'; for f in logs/stage330shift_*.log; do tail -n 1 \$f | grep -a 'JOB FAILED' | cut -c1-160 | sed \"s/^/\$(basename \$f): /\"; done; \
        echo \"steps \$(for f in logs/adni_n4_96_geo16_*_j1p5_*.log; do tail -c 4000 \$f | grep -aE '^step +[0-9]+ global' | tail -n 1 | awk '{print int(\$2 / 2000) * 2}'; done 2> /dev/null | sort -n | uniq -c | awk '{printf \"%sk x%s, \", \$2, \$1}')\"") || { sleep "$POLL"; continue; }
    n=$(grep -cxF "$marks" <<< "$state")
    line="$n of $RUNS runs done; $(grep '^steps' <<< "$state")"
    [ "$line" != "$seen" ] && say "$line" && seen=$line
    grep 'JOB FAILED' <<< "$state" && { say "a job failed; the watcher stops (nothing scored); the other jobs go on"; exit 1; }
    [ "$n" = "$RUNS" ] && break
    sleep "$POLL"
done
submit burden-s330-shiftscore stage330shift_score.log "$CPU" job_shift_score.sh
ended stage330shift_score.log || exit 1
say "scored"
counts=$(remote "cd $R/adni && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' stage330/shift/score_shift.json stage330/shift/logs/*.log stage330/shift/stage305/curves/*.json stage330/shift/stage305/logs/*.log \
    logs/stage330shift_*.log logs/adni_n4_96_geo16_*_j1p5_*.log")
grep -v ':0$' <<< "$counts" | while IFS=: read -r f n; do echo "not copied (looks like a subject ID on $n lines): $f"; done
clean=$(grep ':0$' <<< "$counts" | cut -d: -f1 | tr '\n' ' ')
back=$(mktemp -d "$S/back.XXXX")
remote "cd $R/adni && tar cf - $clean" | tar xf - -C "$back"
mkdir -p "$S/shift/logs" "$S/shift/curves"
find "$back" -name '*.log' -exec mv -t "$S/shift/logs" {} +
find "$back/stage330/shift/stage305/curves" -name '*.json' -exec mv -t "$S/shift/curves" {} +
mv "$back/stage330/shift/score_shift.json" "$S/" && rm -r "$back"
say "brought back $(wc -w <<< "$clean") of $(wc -l <<< "$counts") files"
cd "$S" && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$S/../stage317:$S/../stage305 "$PY" shift330.py rules score_shift.json --summary rules_shift.txt
say "wait_shift330.sh done"
