#!/bin/bash
# When both autoencoder copies with the task have ended: three/ second part and five/ again (codes, readings and layer of r1, r2 only; the rest is there).
cd "$(dirname "$0")" || exit 1; source ../stage368/resources.sh; CPU="$CPU --exclude-node dgxa100-c"
for s in 1 2; do
    until l=$(remote "tail -n 1 $R/adni/logs/stage418p8_9$s.log" < /dev/null | tr -d '\000') && [[ "$l" == *"JOB DONE"* || "$l" == *"JOB FAILED"* ]]; do sleep 20; done
    echo "aim9$s: $l" | cut -c1-300; [[ "$l" == *FAILED* ]] && exit 1
done
remote "ls $R/adni/stage418p/exports | grep -c 'small256w0_c512_20k_j1p5_aerecon_scanonly_s[12]_step20000'" < /dev/null
send() { # NAME FOLDER JOB LOG
    grep -qxF "$1" submitted.txt && { echo "$1 sent before"; return; }
    echo "$1" >> submitted.txt
    remote "runai training standard submit $1 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/$2/$3 second >> $D/adni/logs/$4 2>&1\"" 2>&1 < /dev/null | tail -n 1 | cut -c1-160
}
send burden-s418-three2 stage418three job_three.sh stage418three_second.log
send burden-s418-five2 stage418five job_five.sh stage418five_second.log
bash watch_jobs.sh stage418three_second.log
