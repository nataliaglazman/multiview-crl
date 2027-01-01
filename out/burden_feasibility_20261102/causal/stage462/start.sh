#!/bin/bash
# Submit exactly the two requested controls at 2 mm. Re-entry skips already submitted runs.
set -euo pipefail
cd "$(dirname "$0")"
source ../stage368/resources.sh
exec 9>launch.lock
flock -n 9
sha256sum --quiet -c train.sha256
if [[ ! -s submitted.txt ]]; then
    remote "cd $R && test ! -e stage462 && test ! -e adni/stage462 && mkdir stage462 adni/stage462 && mkdir adni/stage462/logs"
    scp -q -o BatchMode=yes NOTES.md train462.py check.py job_train.sh deps.sha256 train.sha256 "$HOST:$R/stage462/"
fi
remote "cd $R && sha256sum --quiet -c stage462/deps.sha256 && cd stage462 && sha256sum --quiet -c train.sha256"
for arm in auto local; do
    for seed in 42 1 2; do
        name=burden-s462-$arm-s$seed
        if grep -qxF "$name" submitted.txt 2>/dev/null; then continue; fi
        log=$D/adni/stage462/logs/submit_${arm}_s$seed.log
        remote "cd $REPO && test ! -e $log && jobs=\$(runai training standard list --project nglazman) && grep -q Workload <<< \"\$jobs\" && ! grep -qw $name <<< \"\$jobs\" && runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $GPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage462/job_train.sh $arm $seed >> $log 2>&1\""
        echo "$name" >> submitted.txt
        echo "$(date -u) submitted $name"
    done
done
