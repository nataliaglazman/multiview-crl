#!/bin/bash
# Stage 129's CPU job (rules in HANDOFF section 6, written 4 Dec about 15:58), at the user's request ("let's do this" to
# charting the 64- and 256-unit codes at 14 and 17 units). It:
#   - checks, read-only, the 64- and 256-unit exports and twins, stage 118's reports (the replica's reference; they must
#     be the PC's copies), the stage 117, 118, 119, 121 and 124 module copies, the helper modules and tables at the
#     versions stages 117-126 used (adni_width.py and chart_check.py: the committed copies stage 90 charted with), the
#     wheels, no stage 129 output yet, a working runai login and no job of this name;
#   - copies chart_graph.py and job_s129.sh into the checkout's untracked stage129/ (checksums checked);
#   - submits one CPU-only job (no GPU), burden-s129.
# DRY=1 makes the checks and only prints the copy and submit commands.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s129
S=$D/causal/stage129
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

need=""
for w in 64 256; do
    folder=$([ "$w" = 64 ] && echo stage109/c64 || echo stage114/c256)
    for s in 42 1 2; do n=adni_codebatch_predict1_c${w}_20k_s$s; need="$need $folder/exports/$n.npz stage118/floors/$n.npz"; done
done
for f in $need; do remote "test -f $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
remote "test ! -e $R/adni/stage129" || { echo "adni/stage129 already exists"; exit 1; }
echo "inputs are on the cluster"
for g in c64 c256; do same "$D/causal/stage118/$g/graphs.json" "$R/adni/stage118/$g/graphs.json"; done
for f in age_check.py full_graph.py biomarker_graph.py block_graph.py; do same "$D/causal/stage117/$f" "$R/stage117/$f"; done
same "$D/causal/stage118/wide_graph.py" "$R/stage118/wide_graph.py"
same "$D/causal/stage118/compare.py" "$R/stage118/compare.py"
same "$D/causal/stage119/sink_graph.py" "$R/stage119/sink_graph.py"
same "$D/causal/stage121/spline_graph.py" "$R/stage121/spline_graph.py"
same "$D/causal/stage124/ae_graph.py" "$R/stage124/ae_graph.py"
same "$D/causal/stage126/wide32.py" "$R/stage126/wide32.py"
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

run remote "mkdir -p $R/stage129 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in chart_graph.py job_s129.sh; do copy "$S/$f" "$R/stage129/$f"; done
cmd="cd $REPO && bash $D/stage129/job_s129.sh > $D/adni/logs/stage129.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
