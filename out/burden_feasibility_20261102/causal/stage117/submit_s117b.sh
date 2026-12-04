#!/bin/bash
# Stage 117b (rules in HANDOFF section 6, written 3 Dec about 23:30), with the user's go-ahead ("ok let's do that"). It:
#   - checks, read-only, that the cluster has stage 115b's inputs unchanged (scan table, plasma, MMSE, 115b's
#     blocks.json; stage 112b's and stage 90's helper modules at the versions 115b imported), the wheels, no stage 117
#     output yet, a working runai login and no job of this name; that stage117/'s copies on the cluster are unchanged;
#   - copies full_graph.py and job_s117b.sh into the checkout's untracked stage117/ (checksums checked);
#   - submits one CPU-only job (no GPU), burden-s117b.
# DRY=1 makes the checks and only prints the copy and submit commands.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=${JOB:-burden-s117b}
S=$D/causal/stage117
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
hash12() { remote "sha256sum $1" | cut -c1-12; }
expect() { # REMOTE HASH12
    local there
    there=$(hash12 "$1")
    [ "$there" = "$2" ] || { echo "$1 is $there, not $2 as stage 115b used"; exit 1; }
    echo "$(basename "$1") is $2"
}
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
    echo "$(basename "$2") matches (${here:0:12})"
}

for m in biomarker_graph block_graph; do
    [ "$(git show "f0dd7bb:$D/causal/stage115/$m.py" | sha256sum | cut -c1-64)" = "$(sha256sum "$S/$m.py" | cut -c1-64)" ] \
        || { echo "$S/$m.py is not commit f0dd7bb's stage 115 $m.py"; exit 1; }
done
echo "stage117's biomarker_graph.py and block_graph.py are commit f0dd7bb's"
for pick in c2:16:2:11 c:20:42:14; do
    IFS=: read -r folder units seed width <<< "$pick"
    name=adni_codebatch_predict1_c${units}_20k_s$seed
    remote "test -f $R/adni/stage90/$folder/exports/$name.npz && test -f $R/adni/stage112/floors/$name.npz \
        && test -f $R/adni/stage90/$folder/charts/${name}_u$width.npz" \
        || { echo "$name: export, twin or its $width-unit chart missing on the cluster"; exit 1; }
done
echo "the two picks' exports, twins and method charts (11, 14 units) are on the cluster"
remote "test -f $R/adni/bank_n4_64/manifest.csv && test -f $R/adni/stage112b/demographics.csv \
    && test -f $R/adni/stage112b/apoe.csv" || { echo "the manifest or stage 112b's tables are missing"; exit 1; }
expect "$R/adni/stage105/anchors.csv" 9b483b2b54c1
expect "$R/adni/stage115/upenn_plasma.csv" 97cbdc819ff1
expect "$R/adni/stage115/mmse.csv" 448f5fd81875
expect "$R/stage112b/adni_anchors.py" da8b2c4ebbc8
expect "$R/stage112b/adni_confounding.py" d63605f56b51
expect "$R/stage90/adni_width.py" 04369a9e05ec
expect "$R/stage90/chart_check.py" 978d7496f9c3
same "$D/causal/stage115/blocks.json" "$R/adni/stage115/blocks.json"
remote "ls $R/stage115/wheels/causal_learn-0.1.4.8-*.whl > /dev/null" || { echo "no causal-learn wheel"; exit 1; }
remote "test ! -e $R/adni/stage117/graphs_117b.json" || { echo "stage 117b has already scored on the cluster"; exit 1; }
for f in age_check.py biomarker_graph.py block_graph.py; do same "$S/$f" "$R/stage117/$f"; done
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

run remote "mkdir -p $R/stage117 $R/adni/stage117 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in full_graph.py job_s117b.sh; do copy "$S/$f" "$R/stage117/$f"; done
cmd="cd $REPO && bash $D/stage117/job_s117b.sh > $D/adni/logs/stage117b.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
