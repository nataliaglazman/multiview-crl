#!/bin/bash
# Stage 132's CPU job (rules in HANDOFF section 6, written 5 Dec about 10:38), at the user's request ("Sure" to stage
# 112b's benchmark on the wide codes). It checks, read-only, every input on the cluster, that the cluster's stage 122
# score.json (the replica's reference) and the helper modules are the PC's or the committed copies, no stage 132
# output yet, a working runai login and no job of this name; copies the wrapper, the two pinned modules and the job
# into the checkout's untracked stage132/ (checksums checked); and submits one CPU-only job, burden-s132.
# DRY=1 makes the checks and only prints the copy and submit commands.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s132
S=$D/causal/stage132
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
[ "$(sha256sum "$S/adni_confounding.py" | cut -c1-12)" = d63605f56b51 ] || { echo "adni_confounding.py is not the committed copy"; exit 1; }
[ "$(sha256sum "$S/adni_anchors.py" | cut -c1-12)" = da8b2c4ebbc8 ] || { echo "adni_anchors.py is not the committed copy"; exit 1; }
need="stage105/anchors.csv stage112b/demographics.csv stage112b/apoe.csv bank_n4_64/manifest.csv stage122/score.json"
for pick in c2:16:2 c:20:42 c3:32:1; do
    IFS=: read -r folder units seed <<< "$pick"
    n=adni_codebatch_predict1_c${units}_20k_s$seed
    need="$need stage90/$folder/exports/$n.npz stage112/floors/$n.npz"
done
for w in 64 256 512; do
    folder=$(case $w in 64) echo stage109/c64 ;; 256) echo stage114/c256 ;; 512) echo stage127/c512 ;; esac)
    for s in 42 1 2; do
        n=adni_codebatch_predict1_c${w}_20k_s$s
        need="$need $folder/exports/$n.npz"
        [ "$w" != 512 ] && need="$need stage118/floors/$n.npz"
    done
done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
remote "test ! -e $R/adni/stage132" || { echo "adni/stage132 already exists"; exit 1; }
echo "inputs are on the cluster"
same "$D/causal/stage122/out/score.json" "$R/adni/stage122/score.json"
expect "$R/adni/stage105/anchors.csv" 9b483b2b54c1
expect "$R/stage90/adni_width.py" 04369a9e05ec
expect "$R/stage90/chart_check.py" 978d7496f9c3
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage132 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in confounding_wide.py adni_confounding.py adni_anchors.py job_s132.sh; do copy "$S/$f" "$R/stage132/$f"; done
cmd="cd $REPO && bash $D/stage132/job_s132.sh > $D/adni/logs/stage132.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
