#!/bin/bash
# Stage 352, part 2: waits for the 16 regions, submits the scoring job once (CPU), brings back the totals (each file checked for subject IDs). Safe to start again.
#   setsid nohup bash -c "$(cat wait352.sh)" $PWD/wait352.sh > wait.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102 POLL=${POLL:-300}
R=$REPO/$D
remote() { ssh -n -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %T') $*"; }
old=
while true; do
    now=$(remote "cd $R/adni; echo \"\$(ls stage352 | grep -c '^DONE_F16_g.*_s42') of 16 regions done; slowest at step \$(for f in logs/adni_n4_192_F16_g*_aerecon_scanonly_s42.log; do tail -c 4000 \$f | grep -aE '^step +[0-9]+ global' | tail -n 1 | awk '{print int(\$2 / 2000) * 2000}'; done 2> /dev/null | sort -n | head -n 1)\"
        for j in 0 1 2 3; do tail -n 1 logs/stage352_0\$j.log 2> /dev/null | grep -a 'JOB FAILED' | cut -c1-300; done") || { sleep "$POLL"; continue; }
    [ "$now" != "$old" ] && say "$now" && old=$now
    grep -q 'JOB FAILED' <<< "$now" && { say "STOPPED: a training job failed; nothing is scored; the others go on"; exit 1; }
    case "$now" in "16 of 16"*) break ;; esac
    sleep "$POLL"
done
if ! grep -q burden-s352-score submitted.txt; then
    remote "runai training standard submit burden-s352-score --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage352/job_score352.sh >> $D/adni/logs/stage352_score.log 2>&1\"" || { say "STOPPED: the scoring job was not accepted"; exit 1; }
    say "submitted burden-s352-score" | tee -a submitted.txt
fi
while true; do
    last=$(remote "tail -n 1 $R/adni/logs/stage352_score.log 2> /dev/null" | cut -c1-300)
    case "$last" in *"SCORING DONE"*) break ;; *"SCORING FAILED"*) say "$last"; exit 1 ;; esac
    sleep "$POLL"
done
mkdir -p out
for f in $(remote "cd $R/adni && ls stage352/result.json stage352/rule.txt stage352/curves/*.json logs/stage352_0*.log logs/stage352_score.log"); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/$f" out/; else say "not copied (looks like a subject ID on $n lines): $f"; fi
done
say "PART 2 SCORED AND COPIED BACK"
