#!/bin/bash
# Submit exactly the approved three-arm repeat at 1 mm. Re-entry skips already submitted runs.
set -euo pipefail
cd "$(dirname "$0")"
source ../stage368/resources.sh
exec 9>launch.lock
flock -n 9
(cd ../stage462/back && sha256sum --quiet -c receipt.sha256)
OPENBLAS_NUM_THREADS=1 /home/ng24/miniconda3/envs/monai_env/bin/python ../stage462/recount.py ../stage462/back | grep -x PROCEED_1MM
sha256sum --quiet -c train.sha256
if [[ ! -s submitted.txt ]]; then
    remote "cd $R && test ! -e stage470 && test ! -e adni/stage470 && mkdir stage470 adni/stage470 && mkdir adni/stage470/logs"
    scp -q -o BatchMode=yes NOTES.md build.py train470.py check.py export_check.py job.sh deps.sha256 train.sha256 "$HOST:$R/stage470/"
fi
remote "cd $R && sha256sum --quiet -c stage470/deps.sha256 && cd stage470 && sha256sum --quiet -c train.sha256"
for arm in pair local; do
    for seed in 42 1 2; do
        name=burden-s470-$arm-s$seed
        if grep -qxF "$name" submitted.txt 2>/dev/null; then continue; fi
        log=$D/adni/stage470/logs/submit_${arm}_s$seed.log
        remote "cd $REPO && test ! -e $log && jobs=\$(runai training standard list --project nglazman) && grep -q Workload <<< \"\$jobs\" && ! grep -qw $name <<< \"\$jobs\" && runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $GPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage470/job.sh $arm $seed >> $log 2>&1\""
        echo "$name" >> submitted.txt
        echo "$(date -u) submitted $name"
    done
done
