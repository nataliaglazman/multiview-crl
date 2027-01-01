#!/bin/bash
# Called only by launchers for this stage.
set -euo pipefail
source ../stage368/resources.sh
submit475() {
    local tag=$1 resources=$2 action=$3
    local name=burden-s475-$tag log=$D/adni/stage475/logs/submit_$tag.log
    if grep -qxF "$name" submitted.txt 2>/dev/null; then return 0; fi
    remote "cd $REPO && test ! -e $log && jobs=\$(runai training standard list --project nglazman) && grep -q Workload <<< \"\$jobs\" && ! grep -qw $name <<< \"\$jobs\" && runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $resources --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage475/$action >> $log 2>&1\""
    echo "$name" >> submitted.txt
    echo "$(date -u) submitted $name"
}
