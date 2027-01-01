#!/bin/bash
# Stage 334's watcher, started from memory by submit334.sh: bash -c "$(cat wait334.sh)" wait334.sh. Submits the six training jobs, then
# the scoring once all six have their mark, copies the totals back to back/ (each checked for subject IDs) and reads the rules. What it
# submits is noted in submitted.txt, so it can be started again. A job that says it failed stops the watcher; the other jobs go on.
# Stage 333's wait333.sh, adapted.
#   S334_SHOW=1 bash wait334.sh      prints the submissions and stops
set -uo pipefail
S=${S334_HOME:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage334}  # a test sets S334_HOME
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
HOST=aicheadnode REPO=${S334_REPO:-/nfs/home/nglazman/crl-2/multiview-crl} D=out/burden_feasibility_20261102
R=$REPO/$D POLL=${S334_POLL:-300}
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
NO_H="--exclude-node h1 --exclude-node h2 --exclude-node h3"
NO_A100="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d"
CPU="$NO_H --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G"
GPU="$NO_A100 $NO_H --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 48G --cpu-memory-limit 96G"
LOGS='adni_n4_96_codebatch_predict0_c512_20k_j0*_aeenc_scanonly_s*.log'
submit() {  # NAME LOG RESOURCES SCRIPT...: once, however often the watcher starts; tries for 12 hours if Run:ai refuses
    local name=$1 log=$2 needs=$3 try out
    shift 3
    local cmd="cd $REPO && bash $D/stage334/$* >> $D/adni/logs/$log 2>&1"
    local full="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
    [ -n "${S334_SHOW:-}" ] && { echo "$full"; return 0; }
    grep -qxF "$name" "$S/submitted.txt" 2> /dev/null && return 0
    for try in $(seq 72); do
        out=$(remote "$full" 2>&1) && { echo "$name" >> "$S/submitted.txt"; say "submitted $name"; return 0; }
        grep -qi 'already exists' <<< "$out" && { echo "$name" >> "$S/submitted.txt"; say "$name was already submitted"; return 0; }
        say "could not submit $name ($(tail -n 1 <<< "$out" | cut -c1-160)); again in ten minutes"
        sleep $((2 * POLL))
    done
    say "could not submit $name in 12 hours"
    exit 1
}
train_all() { for s in 42 1 2; do for arm in H Z; do submit "burden-s334-${arm,,}-s$s" "stage334_${arm}_s$s.log" "$GPU" job_train.sh "$arm" "$s"; done; done; }
score() { submit burden-s334-score stage334_score.log "$CPU" job_score.sh; }
[ -n "${S334_SHOW:-}" ] && { train_all; score; exit 0; }
train_all
seen=""
while true; do
    state=$(remote "cd $R/adni && ls stage334 2> /dev/null | grep '^DONE_'; for f in logs/stage334_[HZ]_s*.log; do [ -e \$f ] && tail -n 1 \$f | grep -a 'JOB FAILED' | cut -c1-200 | sed \"s/^/\$(basename \$f): /\"; done; \
        echo \"steps \$(for f in logs/$LOGS; do [ -e \$f ] && tail -c 4000 \$f | grep -aE '^step +[0-9]+ global' | tail -n 1 | awk -v n=\$(basename \$f .log | sed -E 's/.*_(j0[p75]*)_.*_(s[0-9]+)/\\1 \\2/; s/ /-/') '{printf \"%s at %s; \", n, int(\$2 / 2000) * 2000}'; done 2> /dev/null)\"") || { sleep "$POLL"; continue; }
    n=$(grep -cxE 'DONE_[HZ]_s(42|1|2)' <<< "$state")
    line="$n of 6 runs done; $(grep '^steps' <<< "$state")"
    [ "$line" != "$seen" ] && say "$line" && seen=$line
    grep 'JOB FAILED' <<< "$state" && { say "a job failed; the watcher stops (nothing scored); the other jobs go on"; exit 1; }
    [ "$n" = 6 ] && break
    sleep "$POLL"
done
score
while true; do
    last=$(remote "tail -n 1 $R/adni/logs/stage334_score.log 2> /dev/null" | cut -c1-200)
    case "$last" in *"JOB DONE"*) break ;; *"JOB FAILED"*) say "$last"; exit 1 ;; esac
    sleep $((POLL / 5 + 1))
done
say "scored"
counts=$(remote "cd $R/adni && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' stage334/score.json stage334/repeat_*.json stage334/curves/*.json stage334/logs/*.log logs/stage334_*.log logs/$LOGS")
grep -v ':0$' <<< "$counts" | while IFS=: read -r f n; do echo "not copied (looks like a subject ID on $n lines): $f"; done
clean=$(grep ':0$' <<< "$counts" | cut -d: -f1 | tr '\n' ' ')
back=$(mktemp -d "$S/back.XXXX")
remote "cd $R/adni && tar cf - $clean" | tar xf - -C "$back"
mkdir -p "$S/logs" "$S/curves"
find "$back" -name '*.log' -exec mv -t "$S/logs" {} +
find "$back/stage334/curves" -name '*.json' -exec mv -t "$S/curves" {} +
mv "$back"/stage334/*.json "$S/" && rm -r "$back"
say "brought back $(wc -w <<< "$clean") of $(wc -l <<< "$counts") files"
cd "$S" && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$S/../stage333:$S/../stage330:$S/../stage317:$S/../stage305 "$PY" score334.py rules score.json "$S/../stage333/score.json" --summary rules.txt
say "wait334.sh done"
