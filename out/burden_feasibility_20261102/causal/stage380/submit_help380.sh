#!/bin/bash
# Stage 380: three helpers for the job (help380.sh), so that four machines share the work; asked for by the user on 27 Dec, 21:05 GMT ("is there any way for it to run faster"). Each is submitted once.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
source ../stage368/resources.sh
remote "test ! -e $R/stage380/help380.sh" && scp -q -o BatchMode=yes help380.sh $HOST:$R/stage380/help380.sh
[ "$(remote "sha256sum $R/stage380/help380.sh" | cut -c1-64)" = "$(sha256sum help380.sh | cut -c1-64)" ] || { echo "help380.sh was not copied whole"; exit 1; }
for i in 1 2 3; do
    NAME=burden-s380-help$i
    grep -qxF $NAME submitted.txt && { echo "$NAME was already submitted"; continue; }
    out=$(remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage380/help380.sh $i >> $D/adni/logs/stage380_help$i.log 2>&1\"" 2>&1) || { echo "Run:ai refused $NAME: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo $NAME >> submitted.txt; echo "$(date '+%F %H:%M:%S') submitted $NAME"
done
