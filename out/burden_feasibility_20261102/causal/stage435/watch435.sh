#!/bin/bash
# Wait for six verified exports, submit a single CPU comparison and fetch only the group summary.
set -euo pipefail
cd "$(dirname "$0")"
exec 9>watch.lock
flock -n 9 || exit 1
root=/nfs/home/nglazman/crl-2/multiview-crl
d=out/burden_feasibility_20261102
base=$root/$d
out=$base/adni/stage435
say() { echo "$(date -u +%FT%TZ) $*"; }
remote() {
    ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 aicheadnode "$@" </dev/null
}
for file in prep train score; do sha256sum --quiet -c "$file.sha256"; done
ready=0
for ((i=0; i<360; ++i)); do
    if state=$(remote "cd $out || exit 1
        for j in M42 R42 M1 R1 M2 R2; do
            if test -s DONE_\$j; then echo \"\$j done\"
            elif test -f logs/\$j.log; then
                awk -v job=\$j '/^step +[0-9]+ global / {step=\$2} END {print job,step+0}' logs/\$j.log
            else echo \"\$j waiting\"; fi
        done"); then
        say "$(echo "$state" | paste -sd ' ' -)"
        if [[ $(grep -cE '^[MR](42|1|2) done$' <<< "$state") == 6 ]]; then ready=1; break; fi
    fi
    sleep 90
done
if (( !ready )); then say 'Training or export still incomplete'; exit 1; fi
if ! grep -q ' burden-s435-score$' submitted.txt; then
    answer=$(remote 'set -e
        cd /nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
        (cd stage435 && sha256sum -c --quiet score.sha256)
        jobs=$(runai training standard list --project nglazman)
        grep -q Workload <<< "$jobs"
        if grep -qw burden-s435-score <<< "$jobs" || test -e adni/stage435/score.log; then
            echo "Score job or output already exists"
        else
            runai training standard submit burden-s435-score --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c "cd /nfs/home/nglazman/crl-2/multiview-crl && bash out/burden_feasibility_20261102/stage435/job_score.sh >> out/burden_feasibility_20261102/adni/stage435/score.log 2>&1"
        fi')
    say "$answer"
    say burden-s435-score >> submitted.txt
fi
for ((i=0; i<360; ++i)); do
    if state=$(remote "cd $out || exit 1
        if test -f summary.sha256 && sha256sum --quiet -c summary.sha256 &&
           test -s summary.json && ! grep -aqE '[0-9]{3}_S_[0-9]{3,5}' summary.json; then
            cut -c1-64 summary.sha256
        elif test -f score.log; then
            grep -aE '^(BASELINES|BIAS |READ |SCORING FAILED|SCORING DONE)' score.log | tail -1 | cut -c1-76
        fi"); then
        if [[ $state =~ ^[0-9a-f]{64}$ ]]; then
            if scp -q -o BatchMode=yes -o ConnectTimeout=20 "aicheadnode:$out/summary.json" summary.partial &&
                [[ "$(sha256sum summary.partial | cut -c1-64)" == "$state" ]]; then
                mv summary.partial summary.json
                say 'Finished. Verified aggregate summary.json'
                exit 0
            fi
        else
            say "Scoring $state"
        fi
    fi
    sleep 60
done
say 'Scoring still incomplete'
exit 1
