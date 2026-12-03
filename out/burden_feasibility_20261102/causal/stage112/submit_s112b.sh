#!/bin/bash
# Stage 112b: stage 112 rerun with its design failure fixed (anchors standardized; covariates from ADNI's demographics
# and APOE tables, Jan 2026), only with the user's OK, which covers copying those two tables to the cluster. It:
#   - checks, read-only, that the cluster has stage 112's three twins, the three picks' exports, runs and chart
#     folders, stage 105's anchor table (9b483b2b54c1), the bank's manifest and PCA bases, an
#     eval/causal/effect_estimation.py equal to the PC's, no stage 112b output yet, a working runai login and no job
#     of this name;
#   - copies adni_confounding.py, adni_anchors.py and job_s112b.sh into the checkout's untracked stage112b/, and the
#     two tables to adni/stage112b/ (checksums checked);
#   - submits one A100 job, burden-s112b.
# DRY=1 makes the checks and only prints the copy and submit commands.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s112b
TABLES=${TABLES:-/home/ng24/projects/siemens/data_adni}
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }

for t in demographics apoe; do test -f "$TABLES/$t.csv" || { echo "no $TABLES/$t.csv"; exit 1; }; done
for name in adni_codebatch_predict1_c16_20k_s2 adni_codebatch_predict1_c20_20k_s42 adni_codebatch_predict1_c32_20k_s1; do
    remote "test -f $R/adni/stage112/floors/$name.npz" || { echo "stage 112's twin $name is missing"; exit 1; }
done
for pick in c2:16:2 c:20:42 c3:32:1; do
    IFS=: read -r folder units seed <<< "$pick"
    name=adni_codebatch_predict1_c${units}_20k_s$seed
    remote "test -f $R/adni/stage90/$folder/exports/$name.npz && test -f $R/adni/runs/$name/report.json \
        && ls $R/adni/stage90/$folder/charts/${name}_u*.npz > /dev/null" \
        || { echo "$name: export, run or charts missing on the cluster"; exit 1; }
done
echo "the three picks' exports, runs and charts are on the cluster"
there=$(remote "sha256sum $R/adni/stage105/anchors.csv" | cut -c1-12)
[ "$there" = 9b483b2b54c1 ] || { echo "the cluster's anchor table is $there, not stage 105's 9b483b2b54c1"; exit 1; }
remote "test -f $R/adni/bank_n4_64/manifest.csv && test -f $R/adni/bank_n4_64/basis_t1.npz \
    && test -f $R/adni/bank_n4_64/basis_flair.npz" || { echo "the bank, its manifest or its bases are missing"; exit 1; }
here=$(sha256sum eval/causal/effect_estimation.py | cut -c1-64)
there=$(remote "sha256sum $REPO/eval/causal/effect_estimation.py" | cut -c1-64)
[ "$here" = "$there" ] || { echo "the cluster's effect_estimation.py is not the PC's (${there:0:12} vs ${here:0:12})"; exit 1; }
echo "anchor table, bank and effect_estimation.py match"
remote "test ! -e $R/adni/stage112b/score.json" || { echo "stage 112b has already scored on the cluster"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -q "$JOB " <<< "$jobs"; then
    echo "a job named $JOB already exists"
    exit 1
fi

run remote "mkdir -p $R/stage112b $R/adni/stage112b $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then
        here=$(sha256sum "$1" | cut -c1-64)
        there=$(remote "sha256sum $2" | cut -c1-64)
        [ "$here" = "$there" ] || { echo "checksum differs for $2"; exit 1; }
        echo "copied $(basename "$1") (${here:0:12})"
    fi
}
copy "$D/causal/stage112/adni_confounding.py" "$R/stage112b/adni_confounding.py"
copy "$D/adni_anchors.py" "$R/stage112b/adni_anchors.py"
copy "$D/causal/stage112/job_s112b.sh" "$R/stage112b/job_s112b.sh"
copy "$TABLES/demographics.csv" "$R/adni/stage112b/demographics.csv"
copy "$TABLES/apoe.csv" "$R/adni/stage112b/apoe.csv"
cmd="cd $REPO && bash $D/stage112b/job_s112b.sh > $D/adni/logs/stage112b.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
