#!/bin/bash
# Stage 380: helpers for the second half (share380.sh), numbers given as arguments; each is submitted once. They replace help380.sh's three, whose order would make them repeat each other's parts.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
source ../stage368/resources.sh
remote "test ! -e $R/stage380/share380.sh" && scp -q -o BatchMode=yes share380.sh $HOST:$R/stage380/share380.sh
[ "$(remote "sha256sum $R/stage380/share380.sh" | cut -c1-64)" = "$(sha256sum share380.sh | cut -c1-64)" ] || { echo "share380.sh was not copied whole"; exit 1; }
for i in "$@"; do
    NAME=burden-s380-share$i
    grep -qxF $NAME submitted.txt && { echo "$NAME was already submitted"; continue; }
    out=$(remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage380/share380.sh $i >> $D/adni/logs/stage380_share$i.log 2>&1\"" 2>&1) || { echo "Run:ai refused $NAME: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo $NAME >> submitted.txt; echo "$(date '+%F %H:%M:%S') submitted $NAME"
done
