#!/bin/bash
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1; T=$S/../..; B=$S/../../../../bank_causal_nofield_fixedpos_s302a
source "$T/../stage368/resources.sh"; CPU="$CPU --exclude-node dgxa100-c"
sha256sum -c --quiet frozen_sets.sha256 || exit 1
NAME=burden-s418-sets LOG=stage418sets.log
grep -qxF $NAME $T/submitted.txt && { echo "sent before"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { echo "Run:ai does not answer"; exit 1; }
grep -q "$NAME " <<< "$jobs" && { echo "exists already"; exit 1; }
remote "mkdir $R/stage418sets $R/stage418sets/bank $R/adni/stage418sets" < /dev/null || exit 1
send() { scp -q -o BatchMode=yes "$1" "$HOST:$R/stage418sets/$2" < /dev/null && [ "$(remote "sha256sum $R/stage418sets/$2" < /dev/null | cut -c1-64)" = "$(sha256sum "$1" | cut -c1-64)" ] || { echo "$1 not copied whole"; exit 1; }; }
for f in RULES.md sets26.py warm.py fly418.py targets26b.npz job_sets.sh frozen_sets.sha256; do send $f $f; done
for f in train_t1_04 train_flair test_t1_04 test_flair; do send $B/$f.npy bank/$f.npy; done
echo $NAME >> $T/submitted.txt
remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage418sets/job_sets.sh >> $D/adni/logs/$LOG 2>&1\"" 2>&1 < /dev/null | tail -n 1 | cut -c1-160
bash $T/watch_jobs.sh $LOG
scp -q -o BatchMode=yes "$HOST:$R/adni/stage418sets/{numbers.npz,logs/run.log}" . < /dev/null; ls -la numbers.npz; tail -n 10 run.log
