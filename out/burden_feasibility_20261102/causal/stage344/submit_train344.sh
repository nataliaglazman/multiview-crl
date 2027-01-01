#!/bin/bash
# Stage 344: submits the three training jobs (burden-s344-s42, -s1 and -s2), one V100 each. The user's OK: 26 December 2026, 10:29 GMT (NOTES.md).   DRY=1: checks only
set -euo pipefail
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
refuse() { echo "REFUSED: $*"; exit 1; }
sha() { sha256sum "$1" | cut -c1-12; }
grep -q '^MOCK TRAIN PASSES' mock344.log && [ job_train344.sh -ot mock344.log ] && [ run344.py -ot mock344.log ] || refuse "the job has no passed trial"
grep -q "stage344/run344.py:$(sha run344.py) " job_train344.sh || refuse "the job names another run344.py"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q "burden-s344" <<< "$jobs" && refuse "a burden-s344 job exists"
[ -z "$(remote "ls -d $R/stage344 $R/adni/stage344 $R/adni/runs/*_j1p5_aerecon_* 2> /dev/null")" ] || refuse "stage 344 already exists on the cluster"
E=codebatch_predict0_c512_20k
for s in 42 1 2; do  # what the job reads
    remote "cd $R/adni/runs && ls adni_n4_96_${E}_j1p5_aeenc_scanonly_s$s/report.json adni_n4_192_${E}_j3_aerecon5_scanonly_s$s/report.json adni_n4_192_${E}_j3_aerecon5_scanonly_s$s/model_20000.pt ../bank_n4_96/train_t1.npy" \
        > /dev/null || refuse "a file that seed $s reads is missing"
done
echo "checks passed"
[ "${DRY:-0}" = 1 ] && exit 0
remote "mkdir -p $R/stage344 $R/adni/logs"
for f in run344.py job_train344.sh; do
    remote "cat > $R/stage344/$f" < "$f"
    [ "$(remote "sha256sum $R/stage344/$f" | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
for s in 42 1 2; do
    remote "runai training standard submit burden-s344-s$s --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d --exclude-node h1 --exclude-node h2 --exclude-node h3 \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 48G --cpu-memory-limit 96G --backoff-limit 50 \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage344/job_train344.sh $s >> $D/adni/logs/stage344_s$s.log 2>&1\""
    echo "submitted burden-s344-s$s"
done
