#!/bin/bash
# sends part AA once; waits; brings back group results
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../../stage368/resources.sh"; CPU="$CPU --exclude-node dgxa100-c"
sha256sum -c --quiet frozen_penalty.sha256 || exit 1
NAME=burden-s418-penalties LOG=stage418penalties.log
grep -qxF $NAME ../submitted.txt && { echo "sent before"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { echo "Run:ai does not answer"; exit 1; }
grep -q "$NAME " <<< "$jobs" && { echo "exists already"; exit 1; }
remote "mkdir -p $R/stage418bends" < /dev/null || exit 1
for f in RULES_AA.md RULES_AA2.md penalty_bends.py bend418.py adni_bends.py cond_bends.py first_bends.py thrown3_bends.py back_things.py share_bends.py scanner_bends.py groups419.json job_penalty.sh frozen_penalty.sha256; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage418bends/$f" < /dev/null && [ "$(remote "sha256sum $R/stage418bends/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { echo "$f not copied whole"; exit 1; }
done
echo $NAME >> ../submitted.txt
remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage418bends/job_penalty.sh >> $D/adni/logs/$LOG 2>&1\"" 2>&1 < /dev/null | tail -n 1 | cut -c1-160
bash ../watch_jobs.sh $LOG
mkdir -p back
for f in scanner_penalty.txt logs/penalty.log; do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage418bends/$f" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/stage418bends/$f" back/ < /dev/null || echo "not copied: $f"
done
cat back/scanner_penalty.txt
