#!/bin/bash
# Stage 121 part B's CPU job (rules in HANDOFF section 6, written 4 Dec about 10:45), at the user's request ("ok" to
# the linear test with every conditioning node entered flexibly: a synthetic check on the PC, then one small cluster
# CPU job; part A passed on the PC). It:
#   - checks, read-only, every group's exports, twins and charts, stage 117b's and 118's outputs on the cluster (the
#     replica's references), the stage 117, 118 and 119 module copies, the helper modules and tables at the versions
#     stages 115b, 117 and 118 used, the wheels, no stage 121 output yet, a working runai login and no job of this name;
#   - copies spline_graph.py and job_s121.sh into the checkout's untracked stage121/ (checksums checked);
#   - submits one CPU-only job (no GPU), burden-s121.
# DRY=1 makes the checks and only prints the copy and submit commands.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
PICKED="charts refs c64 c256"
JOB=burden-s121
S=$D/causal/stage121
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

for GROUP in $PICKED; do
    case "$GROUP" in
        charts) need="stage90/c2/exports/adni_codebatch_predict1_c16_20k_s2.npz stage112/floors/adni_codebatch_predict1_c16_20k_s2.npz
stage90/c2/charts/adni_codebatch_predict1_c16_20k_s2_u11.npz stage90/c/exports/adni_codebatch_predict1_c20_20k_s42.npz
stage112/floors/adni_codebatch_predict1_c20_20k_s42.npz stage90/c/charts/adni_codebatch_predict1_c20_20k_s42_u14.npz
stage117/graphs_117b.json stage115/blocks.json" ;;
        refs) need="stage90/c2/exports/adni_codebatch_predict1_c16_20k_s2.npz stage112/floors/adni_codebatch_predict1_c16_20k_s2.npz
stage90/c/exports/adni_codebatch_predict1_c20_20k_s42.npz stage112/floors/adni_codebatch_predict1_c20_20k_s42.npz
stage118/refs/graphs.json" ;;
        c64 | c256)
            w=${GROUP#c}
            folder=$([ "$w" = 64 ] && echo stage109/c64 || echo stage114/c256)
            need="stage118/$GROUP/graphs.json $(for s in 42 1 2; do n=adni_codebatch_predict1_c${w}_20k_s$s; echo "$folder/exports/$n.npz stage118/floors/$n.npz"; done)" ;;
        *) echo "PICKED must be among charts, refs, c64 and c256"; exit 1 ;;
    esac
    for f in $need; do remote "test -f $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
    remote "test ! -e $R/adni/stage121/$GROUP/s121.json" || { echo "stage 121 $GROUP has already scored"; exit 1; }
    echo "$GROUP: inputs and references are on the cluster"
done
same "$D/causal/stage117/graphs_117b.json" "$R/adni/stage117/graphs_117b.json"
same "$D/causal/stage115/blocks.json" "$R/adni/stage115/blocks.json"
for g in refs c64 c256; do same "$D/causal/stage118/$g/graphs.json" "$R/adni/stage118/$g/graphs.json"; done
for f in age_check.py full_graph.py biomarker_graph.py block_graph.py; do same "$D/causal/stage117/$f" "$R/stage117/$f"; done
same "$D/causal/stage118/wide_graph.py" "$R/stage118/wide_graph.py"
same "$D/causal/stage118/compare.py" "$R/stage118/compare.py"
same "$D/causal/stage119/sink_graph.py" "$R/stage119/sink_graph.py"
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

run remote "mkdir -p $R/stage121 $R/adni/logs $R/adni/stage121"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in spline_graph.py job_s121.sh; do copy "$S/$f" "$R/stage121/$f"; done
cmd="cd $REPO && bash $D/stage121/job_s121.sh > $D/adni/logs/stage121.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
