#!/bin/bash
# Stage 105, FreeSurfer anchors on ADNI (rules in HANDOFF section 6, written 1 Dec before any result). Run on the PC
# only with the user's OK, which covers copying the per-subject anchor table to the cluster. It:
#   - rebuilds the anchor table from PC-side sources into a temporary folder (no copy stays on the PC);
#   - checks, read-only, that the cluster has stage 90's nine exports, runs and chart folders, the bank, its manifest
#     and PCA bases, stage90's copies of panel_check, pool_check and chart_check (the PC's checksums), no stage 105
#     output yet, a working runai login and no job of this name;
#   - copies adni_anchors.py and job_s105.sh into the checkout's untracked stage105/, and the table to
#     adni/stage105/anchors.csv (checksums checked);
#   - submits one A100 job, burden-s105.
# DRY=1 makes the checks and only prints the copy and submit commands.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s105
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
FREESURFER=${FREESURFER:-/home/ng24/projects/siemens/data_adni/freesurfer.csv}
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

"$PY" "$D/adni_anchors.py" table "$TMP/anchors.csv" --freesurfer "$FREESURFER" \
    --registered /data/natalia/ADNI_registered --raw /data/natalia/ADNI /data/natalia/ADNI_FLAIR/ADNI

for pass in c2:16 c:20 c3:32; do
    folder=${pass%%:*}
    units=${pass##*:}
    for seed in 42 1 2; do
        name=adni_codebatch_predict1_c${units}_20k_s$seed
        remote "test -f $R/adni/stage90/$folder/exports/$name.npz && test -f $R/adni/runs/$name/report.json" \
            || { echo "$name: export or run missing on the cluster"; exit 1; }
    done
    n=$(remote "ls $R/adni/stage90/$folder/charts | grep -c '_u[0-9]*\.npz$'")
    echo "stage 90 $folder: $n saved charts"
    [ "$n" -gt 0 ] || { echo "no saved charts in stage90/$folder"; exit 1; }
done
remote "test -f $R/adni/bank_n4_64/manifest.csv && test -f $R/adni/bank_n4_64/basis_t1.npz \
    && test -f $R/adni/bank_n4_64/basis_flair.npz" || { echo "the bank, its manifest or its bases are missing"; exit 1; }
for f in panel_check.py pool_check.py chart_check.py; do
    here=$(sha256sum "$D/$f" | cut -c1-64)
    there=$(remote "sha256sum $R/stage90/$f" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "the cluster's stage90/$f is not the PC's (${there:0:12} vs ${here:0:12})"; exit 1; }
done
echo "stage90's panel_check, pool_check and chart_check match the PC's"
remote "test ! -e $R/adni/stage105/score.json" || { echo "stage 105 has already scored on the cluster"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -q "$JOB" <<< "$jobs"; then
    echo "a job named $JOB already exists"
    exit 1
fi

run remote "mkdir -p $R/stage105 $R/adni/stage105"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then
        here=$(sha256sum "$1" | cut -c1-64)
        there=$(remote "sha256sum $2" | cut -c1-64)
        [ "$here" = "$there" ] || { echo "checksum differs for $2"; exit 1; }
        echo "copied $(basename "$1") (${here:0:12})"
    fi
}
copy "$D/adni_anchors.py" "$R/stage105/adni_anchors.py"
copy "$D/causal/stage105/job_s105.sh" "$R/stage105/job_s105.sh"
copy "$TMP/anchors.csv" "$R/adni/stage105/anchors.csv"
cmd="cd $REPO && bash $D/stage105/job_s105.sh > $D/adni/logs/stage105.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
