#!/bin/bash
# Stage 118's CPU job for one group (rules in HANDOFF section 6, written 4 Dec about 00:30), with the user's
# go-ahead (the choices of about 00:05). GROUP=refs, c64 or c256. It:
#   - checks, read-only, the group's exports and twins, stage 117's copies on the cluster, the helper modules and
#     tables at the versions stages 115b and 117 used, the wheels, no output for this group yet, a working runai login
#     and no job of this name;
#   - copies wide_graph.py and job_s118.sh into the checkout's untracked stage118/ (checksums checked);
#   - submits one CPU-only job (no GPU), burden-s118-GROUP.
# DRY=1 makes the checks and only prints the copy and submit commands.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
GROUP=${GROUP:?set GROUP to refs, c64 or c256}
JOB=${JOB:-burden-s118-$GROUP}
S=$D/causal/stage118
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

case "$GROUP" in
    refs) pairs="stage90/c2/exports/adni_codebatch_predict1_c16_20k_s2.npz:stage112/floors/adni_codebatch_predict1_c16_20k_s2.npz
stage90/c/exports/adni_codebatch_predict1_c20_20k_s42.npz:stage112/floors/adni_codebatch_predict1_c20_20k_s42.npz" ;;
    c64 | c256)
        w=${GROUP#c}
        folder=$([ "$w" = 64 ] && echo stage109/c64 || echo stage114/c256)
        pairs=$(for s in 42 1 2; do n=adni_codebatch_predict1_c${w}_20k_s$s; echo "$folder/exports/$n.npz:stage118/floors/$n.npz"; done) ;;
    *) echo "GROUP must be refs, c64 or c256"; exit 1 ;;
esac
for p in $pairs; do
    remote "test -f $R/adni/${p%%:*} && test -f $R/adni/${p##*:}" || { echo "missing on the cluster: $p"; exit 1; }
done
echo "the $GROUP exports and twins are on the cluster"
for f in age_check.py full_graph.py biomarker_graph.py block_graph.py; do same "$D/causal/stage117/$f" "$R/stage117/$f"; done
expect "$R/adni/stage105/anchors.csv" 9b483b2b54c1
expect "$R/adni/stage115/upenn_plasma.csv" 97cbdc819ff1
expect "$R/adni/stage115/mmse.csv" 448f5fd81875
expect "$R/stage112b/adni_anchors.py" da8b2c4ebbc8
expect "$R/stage112b/adni_confounding.py" d63605f56b51
expect "$R/stage90/adni_width.py" 04369a9e05ec
expect "$R/stage90/chart_check.py" 978d7496f9c3
remote "ls $R/stage115/wheels/causal_learn-0.1.4.8-*.whl > /dev/null" || { echo "no causal-learn wheel"; exit 1; }
remote "test ! -e $R/adni/stage118/$GROUP/graphs.json" || { echo "stage 118 $GROUP has already scored"; exit 1; }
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

run remote "mkdir -p $R/stage118 $R/adni/stage118/$GROUP $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in wide_graph.py job_s118.sh; do copy "$S/$f" "$R/stage118/$f"; done
cmd="cd $REPO && GROUP=$GROUP bash $D/stage118/job_s118.sh > $D/adni/logs/stage118_$GROUP.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
