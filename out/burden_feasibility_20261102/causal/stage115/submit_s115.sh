#!/bin/bash
# Stage 115 (rules in HANDOFF section 6, written 3 Dec about 11:05, amended about 11:15): causal discovery on ADNI's
# codes with the UPenn plasma markers and MMSE, at the user's request (3 Dec about 10:55 and 11:10), which covers
# copying mmse.csv to the cluster beside the plasma table (copied about 10:58). It:
#   - checks, read-only, that the cluster has stage 112's two ruled twins and the two picks' exports, stage 112b's
#     covariate tables and the bank's manifest; that its stage112b/adni_confounding.py and adni_anchors.py are the
#     PC's; that the plasma table is the PC's; no stage 115 output yet; a working runai login and no job of this name;
#   - copies biomarker_graph.py, job_s115.sh and the wheels into the checkout's untracked stage115/, and mmse.csv to
#     adni/stage115/ (checksums checked);
#   - submits one CPU-only job (no GPU), burden-s115.
# DRY=1 makes the checks and only prints the copy and submit commands.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=${JOB:-burden-s115}
TABLES=${TABLES:-/home/ng24/projects/siemens/data_adni}
WHEELS=${WHEELS:?set WHEELS to the folder of wheels}
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
    echo "$(basename "$2") matches (${here:0:12})"
}

test -f "$TABLES/mmse.csv" || { echo "no $TABLES/mmse.csv"; exit 1; }
ls "$WHEELS"/causal_learn-0.1.4.8-*.whl "$WHEELS"/matplotlib-3.9.4-*.whl > /dev/null
for pick in c2:16:2:11 c:20:42:14; do
    IFS=: read -r folder units seed width <<< "$pick"
    name=adni_codebatch_predict1_c${units}_20k_s$seed
    remote "test -f $R/adni/stage90/$folder/exports/$name.npz && test -f $R/adni/stage112/floors/$name.npz \
        && test -f $R/adni/stage90/$folder/charts/${name}_u$width.npz" \
        || { echo "$name: export, twin or its $width-unit chart missing on the cluster"; exit 1; }
done
echo "the two picks' exports, twins and method charts (11, 14 units) are on the cluster"
same "$D/adni_width.py" "$R/stage90/adni_width.py"
same "$D/chart_check.py" "$R/stage90/chart_check.py"
remote "test -f $R/adni/bank_n4_64/manifest.csv && test -f $R/adni/stage112b/demographics.csv \
    && test -f $R/adni/stage112b/apoe.csv" || { echo "the manifest or stage 112b's tables are missing"; exit 1; }
same "$D/causal/stage112/adni_confounding.py" "$R/stage112b/adni_confounding.py"
same "$D/adni_anchors.py" "$R/stage112b/adni_anchors.py"
same "$TABLES/upenn-plasma.csv" "$R/adni/stage115/upenn_plasma.csv"
table=$(remote "sha256sum $R/adni/stage105/anchors.csv" | cut -c1-12)  # scan dates and pairing only
[ "$table" = 9b483b2b54c1 ] || { echo "the scan table is $table, not stage 105's 9b483b2b54c1"; exit 1; }
remote "test ! -e $R/adni/stage115/graphs.json" || { echo "stage 115 has already scored on the cluster"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
if grep -q "$JOB " <<< "$jobs"; then
    echo "a job named $JOB already exists"
    exit 1
fi
echo "checks passed"

run remote "mkdir -p $R/stage115/wheels $R/adni/stage115 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
copy "$D/causal/stage115/biomarker_graph.py" "$R/stage115/biomarker_graph.py"
copy "$D/causal/stage115/job_s115.sh" "$R/stage115/job_s115.sh"
copy "$TABLES/mmse.csv" "$R/adni/stage115/mmse.csv"
for w in "$WHEELS"/*.whl; do copy "$w" "$R/stage115/wheels/$(basename "$w")"; done
cmd="cd $REPO && bash $D/stage115/job_s115.sh > $D/adni/logs/stage115.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 32G --cpu-memory-limit 64G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
