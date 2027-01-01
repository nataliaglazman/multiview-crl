#!/usr/bin/env bash
# PC watcher for the approved stage 402 jobs. The GPU jobs were already submitted.
# Copy of wait402c.sh that also ignores burden-s402-s42-b-b, the second copy of seed 42 that guard402.sh stopped.
# Never submits training or transfers codes, and submits the scoring job at most once.
set -euo pipefail
cd "$(dirname "$0")"
repo=/nfs/home/nglazman/crl-2/multiview-crl
d=out/burden_feasibility_20261102
output=$repo/$d/adni/stage402
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 aicheadnode "$@"; }
name=burden-s402-score
mkdir -p aggregate
exec 9>aggregate/watcher.lock
flock -n 9 || { echo "watcher already running"; exit 1; }
while :; do
    if ! snapshot=$(remote "cd $output && {
        date -u
        for s in 42 1 2; do
            if test -f DONE_s\$s; then echo done_\$s; else
                awk -v seed=\$s '/ start seed /{step=0} /^step +[0-9]+ global /{step=\$2} END{print \"seed\",seed,\"step\",step+0}' train_s\$s.log
            fi
        done
        if test -f DONE_score; then echo scored; fi
        runai training standard list --project nglazman | awk '/burden-s402-/ && \$1 != \"burden-s402-s42-b-b\" {state[\$1]=\$4} END{for(n in state) if(!((n \"-b\") in state)) print n,state[n]}'
    }"); then
        echo "status temporarily unavailable"
        sleep 120
        continue
    fi
    echo "$snapshot"
    if grep -qx scored <<<"$snapshot"; then
        for f in result.json recount.txt by_measure.csv; do
            remote "cd $output && ! grep -qE '[0-9]{3}_S_[0-9]{3,5}' $f && cat $f" > "aggregate/$f.partial"
            test -s "aggregate/$f.partial"
            mv "aggregate/$f.partial" "aggregate/$f"
        done
        cat aggregate/recount.txt
        echo "aggregate results received"
        break
    fi
    if grep -Eq ' (Failed|Stopped|Deleted|Suspended)$' <<<"$snapshot"; then
        echo "a workload needs attention"
        exit 1
    fi
    if grep -q "^$name " <<<"$snapshot"; then
        if grep -q "^$name Completed" <<<"$snapshot"; then
            echo "score finished without a completion marker"
            exit 1
        fi
        sleep 60
    elif [ "$(grep -c '^done_' <<<"$snapshot")" = 3 ]; then
        # Prevent a second submission even after a network failure or a lost response.
        remote "cd $repo && (cd $d/stage402 && sha256sum -c --quiet train.sha256 score.sha256) &&
            jobs=\$(runai training standard list --project nglazman) &&
            ! grep -q '$name ' <<<\"\$jobs\" &&
            mkdir $output/score_submission &&
            runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl \
                --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 \
                --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 48G --cpu-memory-limit 96G \
                --backoff-limit 2 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c 'cd $repo && bash $d/stage402/job_score.sh'"
        sleep 60
    else
        sleep 300
    fi
done
