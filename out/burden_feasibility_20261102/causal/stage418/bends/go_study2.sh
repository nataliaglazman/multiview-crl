#!/bin/bash
# usage: go_study.sh PACK ROUND OF     sends the studies of parts U2 and U3 in OF shards, waits, brings the estimates (simulated people) back
set -uo pipefail
cd "$(dirname "$0")" || exit 1; P=$1 ROUND=$2 OF=$3
source ../../stage368/resources.sh; CPU="$CPU --exclude-node dgxa100-c"; X=stage418studyU2
(cd ../../.. && sha256sum -c --quiet causal/stage418/bends/frozen_U2.sha256) || exit 1
(cd ../../.. && sha256sum "causal/stage418/bends/$P") > "$P.sha256"
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { echo "Run:ai does not answer"; exit 1; }
for f in $(cut -c67- frozen_U2.sha256) causal/stage418/bends/{frozen_U2.sha256,$P,$P.sha256}; do
    remote "mkdir -p $R/$X/$(dirname "$f")" < /dev/null && scp -q -o BatchMode=yes "../../../$f" "$HOST:$R/$X/$f" < /dev/null && [ "$(remote "sha256sum $R/$X/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "../../../$f" | cut -c1-64)" ] || { echo "$f not copied whole"; exit 1; }
done
for ((i = 0; i < OF; i++)); do
    NAME=burden-s418-studytwo$ROUND-$i
    grep -qxF "$NAME" ../submitted.txt && { echo "$NAME sent before"; exit 1; }
    grep -q "$NAME " <<< "$jobs" && { echo "$NAME exists already"; exit 1; }
    echo "$NAME" >> ../submitted.txt
    remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/$X/causal/stage418/bends/job_study2.sh $P $i $OF >> $D/adni/logs/stage418studytwo$ROUND-$i.log 2>&1\"" 2>&1 < /dev/null | tail -n 1 | cut -c1-160
done
for ((i = 0; i < OF; i++)); do bash ../watch_jobs.sh "stage418studytwo$ROUND-$i.log"; done
mkdir -p U2_runs && scp -q -o BatchMode=yes "$HOST:$R/$X/causal/stage418/bends/U2_runs/*.npy" U2_runs/ < /dev/null; ls U2_runs | wc -l
echo "$(date -u '+%F %T') STUDIES BACK"
