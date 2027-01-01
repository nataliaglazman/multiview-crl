#!/bin/bash
# Sends stage 482's one processor job once.   bash go482.sh [dry]   (dry: every check, nothing sent)
set -uo pipefail
cd "$(dirname "$0")" || exit 1
source /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage368/resources.sh; CPU="$CPU --exclude-node dgxa100-c"
FILES="RULES.md graph482.py brain482.py recount482.py recount434.py answer482.py job482.sh"
sha256sum -c --quiet frozen.sha256 || exit 1
[ "$(awk '{print $2}' frozen.sha256 | sort | xargs)" = "$(tr ' ' '\n' <<< "$FILES" | sort | xargs)" ] || { echo "the frozen list holds other files"; exit 1; }
[ -s frozen_at.txt ] || { echo "not frozen"; exit 1; }
[ -e submitted.txt ] && { echo "sent before"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$jobs" || { echo "Run:ai does not answer"; exit 1; }
grep -q "burden-s482" <<< "$jobs" && { echo "exists already"; exit 1; }
[ "$(remote "ls -d $R/stage482 $R/adni/stage482 2> /dev/null | wc -l" < /dev/null)" = 0 ] || { echo "a folder of this stage is there already"; exit 1; }
remote "cd $R/stage433 && sha256sum -c --quiet frozen.sha256 && cd ../stage434 && sha256sum -c --quiet frozen.sha256 && cd ../stage418u && sha256sum -c --quiet frozen_u.sha256 && ls $R/adni/stage476/exports/adni_n4_96_codebatch_predict0_aimpairs476F_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz > /dev/null" < /dev/null || { echo "a file of an older stage is missing or changed"; exit 1; }
[ "${1:-}" = dry ] && { echo "all checks pass, nothing sent"; exit 0; }
remote "mkdir $R/stage482" < /dev/null || exit 1
for f in $FILES frozen.sha256; do
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage482/$f" < /dev/null && [ "$(remote "sha256sum $R/stage482/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { echo "$f not copied whole"; exit 1; }
done
echo "burden-s482-graph" >> submitted.txt
remote "runai training standard submit burden-s482-graph --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage482/job482.sh >> $D/adni/logs/stage482.log 2>&1\"" 2>&1 < /dev/null | tail -n 1 | cut -c1-160
