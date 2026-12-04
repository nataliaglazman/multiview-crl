#!/bin/bash
# Stage 124's CPU job (rules in HANDOFF section 6, written 4 Dec about 12:05), at the user's request ("yeah" to the
# plan, Run:ai job included). It:
#   - checks, read-only, stage 120's autoencoder exports and graphs.csv (the replica's reference; it must be the PC's
#     copy), the 20-unit export that fixes the subject order, every contrastive group's exports, twins and charts, the
#     stage 117, 118, 119 and 121 module copies, the helper modules and tables at the versions stages 117-121 used, the
#     wheels, no stage 124 output yet, a working runai login and no job of this name; prints the exports' checksums;
#   - copies ae_graph.py and job_s124.sh into the checkout's untracked stage124/ (checksums checked);
#   - submits one CPU-only job (no GPU), burden-s124.
# DRY=1 makes the checks and only prints the copy and submit commands.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s124
S=$D/causal/stage124
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
expect() { # REMOTE HASH12
    local there
    there=$(remote "sha256sum $1" | cut -c1-12)
    [ "$there" = "$2" ] || { echo "$1 is $there, not $2"; exit 1; }
    echo "$(basename "$1") is $2"
}
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
    echo "$(basename "$2") matches (${here:0:12})"
}

need="stage120/trained.npz stage120/untrained.npz stage120/graphs.csv stage121/charts/s121.json
stage90/c2/exports/adni_codebatch_predict1_c16_20k_s2.npz stage112/floors/adni_codebatch_predict1_c16_20k_s2.npz
stage90/c2/charts/adni_codebatch_predict1_c16_20k_s2_u11.npz stage90/c/exports/adni_codebatch_predict1_c20_20k_s42.npz
stage112/floors/adni_codebatch_predict1_c20_20k_s42.npz stage90/c/charts/adni_codebatch_predict1_c20_20k_s42_u14.npz"
for w in 64 256; do
    folder=$([ "$w" = 64 ] && echo stage109/c64 || echo stage114/c256)
    for s in 42 1 2; do n=adni_codebatch_predict1_c${w}_20k_s$s; need="$need $folder/exports/$n.npz stage118/floors/$n.npz"; done
done
for f in $need; do remote "test -f $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
remote "test ! -e $R/adni/stage124/s124_ae.json" || { echo "stage 124 has already scored"; exit 1; }
echo "inputs are on the cluster"
for f in trained.npz untrained.npz; do echo "stage120/$f: $(remote "sha256sum $R/adni/stage120/$f" | cut -c1-12)"; done
same "$D/causal/stage120/out/graphs.csv" "$R/adni/stage120/graphs.csv"
same "$D/causal/stage121/charts/s121.json" "$R/adni/stage121/charts/s121.json"
for f in age_check.py full_graph.py biomarker_graph.py block_graph.py; do same "$D/causal/stage117/$f" "$R/stage117/$f"; done
same "$D/causal/stage118/wide_graph.py" "$R/stage118/wide_graph.py"
same "$D/causal/stage118/compare.py" "$R/stage118/compare.py"
same "$D/causal/stage119/sink_graph.py" "$R/stage119/sink_graph.py"
same "$D/causal/stage121/spline_graph.py" "$R/stage121/spline_graph.py"
expect "$R/adni/stage105/anchors.csv" 9b483b2b54c1
expect "$R/adni/stage115/upenn_plasma.csv" 97cbdc819ff1
expect "$R/adni/stage115/mmse.csv" 448f5fd81875
expect "$R/stage112b/adni_anchors.py" da8b2c4ebbc8
expect "$R/stage112b/adni_confounding.py" d63605f56b51
expect "$R/stage90/adni_width.py" 04369a9e05ec
expect "$R/stage90/chart_check.py" 978d7496f9c3
remote "ls $R/stage115/wheels/causal_learn-0.1.4.8-*.whl > /dev/null" || { echo "no causal-learn wheel"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"

run remote "mkdir -p $R/stage124 $R/adni/logs $R/adni/stage124"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in ae_graph.py job_s124.sh; do copy "$S/$f" "$R/stage124/$f"; done
cmd="cd $REPO && bash $D/stage124/job_s124.sh > $D/adni/logs/stage124.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
