#!/bin/bash
# Stage 139's CPU job (rules in HANDOFF section 6, written 7 Dec about 00:52, before any result). Run on the PC with the
# user's OK. Nothing per subject is copied: UCSFFSX7 is stage 138's cluster copy (adni/stage138/, checksum checked) and
# the covariate tables are stage 112b's (adni/stage112b/). Read-only checks first: the pinned modules, the tests on the
# PC, every input on the cluster (stage 138's, stage 112b's tables, stage 122's and stage 134's score.json for the
# replicas), the helper modules as stage 138 checked them, no adni/stage139 or stage139/ yet, a working runai login and
# no job of this name. Then it copies own_parts.py, the pinned adni_anchors.py, shared_measures.py and
# adni_confounding.py, and job_s139.sh into the checkout's untracked stage139/ (checksums checked), submits one
# CPU-only job, burden-s139, and starts wait_s139.sh. DRY=1 makes the checks and only prints the copies and the
# submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s139
S=$D/causal/stage139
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
for pair in adni_anchors.py:da8b2c4ebbc8 shared_measures.py:bc51d9a6b49d adni_confounding.py:d63605f56b51; do
    IFS=: read -r f want <<< "$pair"
    [ "$(sha256sum "$S/$f" | cut -c1-12)" = "$want" ] || { echo "$f is not the pinned copy"; exit 1; }
done
PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -m unittest -q \
    "$S/test_own_parts.py" > /dev/null 2>&1 || { echo "stage 139's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
need="stage105/anchors.csv stage134/score.json stage122/score.json stage138/freesurfer.csv bank_n4_64/manifest.csv"
need="$need stage112b/demographics.csv stage112b/apoe.csv stage120/trained.npz stage120/untrained.npz"
need="$need stage115b_autoencoder/trained.npz stage115b_autoencoder/untrained.npz"
for pick in c2:16:2 c:20:42 c3:32:1; do
    IFS=: read -r folder units seed <<< "$pick"
    n=adni_codebatch_predict1_c${units}_20k_s$seed
    need="$need stage90/$folder/exports/$n.npz stage112/floors/$n.npz"
    case $units in 16) w=11 ;; 20) w=14 ;; 32) w=24 ;; esac
    need="$need stage90/$folder/charts/${n}_u$w.npz"
done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
remote "test ! -e $R/adni/stage139 && test ! -e $R/stage139" || { echo "adni/stage139 or stage139/ already exists"; exit 1; }
echo "inputs are on the cluster"
expect "$R/adni/stage105/anchors.csv" 9b483b2b54c1
expect "$R/adni/stage138/freesurfer.csv" c121d1fd11f4
expect "$R/stage90/adni_width.py" 04369a9e05ec
expect "$R/stage90/chart_check.py" 978d7496f9c3
for f in panel_check.py pool_check.py; do  # the job reads stage90's copies, as stages 134 and 138 did
    remote "test -f $R/stage90/$f" || { echo "missing on the cluster: stage90/$f"; exit 1; }
    echo "stage90/$f is $(remote "sha256sum $R/stage90/$f" | cut -c1-12)"
done
remote "test -d $REPO/eval/causal" || { echo "the cluster checkout lacks eval/causal"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage139 $R/adni/stage139 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in own_parts.py adni_anchors.py shared_measures.py adni_confounding.py job_s139.sh; do
    copy "$S/$f" "$R/stage139/$f"
done
cmd="cd $REPO && bash $D/stage139/job_s139.sh > $D/adni/logs/stage139.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s139.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait_s139.sh is watching in the background (log $S/wait.log)"
fi
