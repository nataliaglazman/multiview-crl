#!/bin/bash
# Stage 140's CPU job (rules in HANDOFF section 6, written 7 Dec about 08:30, before any result). Run on the PC with the
# user's OK. Nothing per subject is copied: the job reads stage 131's exports, both banks and stage 139's inputs where
# they are on the cluster. Read-only checks first: the pinned modules, the tests on the PC, every input on the cluster,
# stage 131's score.json there against the PC's copy (stage 131's replica), stage 139's score.json on the PC (stage
# 139's replica, read on the PC), no adni/stage140 or stage140/ yet, a working runai login and no job of this name.
# Then it copies resolution_own.py, stage 139's own_parts.py and the pinned adni_anchors.py, shared_measures.py and
# adni_confounding.py, and job_s140.sh into the checkout's untracked stage140/ (checksums checked), submits one
# CPU-only job, burden-s140, and starts wait_s140.sh. DRY=1 makes the checks and only prints the copies and the
# submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s140
S=$D/causal/stage140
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
for pair in adni_anchors.py:da8b2c4ebbc8 shared_measures.py:bc51d9a6b49d adni_confounding.py:d63605f56b51 \
    own_parts.py:11daf0021267; do
    IFS=: read -r f want <<< "$pair"
    [ "$(sha256sum "$S/$f" | cut -c1-12)" = "$want" ] || { echo "$f is not the pinned copy"; exit 1; }
done
[ "$(sha256sum "$D/causal/stage139/score.json" | cut -c1-12)" = ffd365e32646 ] \
    || { echo "causal/stage139/score.json is not stage 139's"; exit 1; }
PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -m unittest -q \
    "$S/test_resolution_own.py" > /dev/null 2>&1 || { echo "stage 140's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
need="stage105/anchors.csv stage122/score.json stage138/freesurfer.csv bank_n4_64/manifest.csv stage131/score.json"
need="$need stage112b/demographics.csv stage112b/apoe.csv"
for seed in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$seed.npz"
    need="$need stage131/exports/adni_codebatch_predict1_c20_20k_s$seed.npz"
done
for bank in bank_n4_64 bank_n4_96; do
    for key in t1 flair; do
        need="$need $bank/basis_$key.npz"
        for split in train val test; do need="$need $bank/${split}_$key.npy"; done
    done
    for split in train val test; do need="$need $bank/${split}_ids.npy"; done
done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
remote "test ! -e $R/adni/stage140 && test ! -e $R/stage140" || { echo "adni/stage140 or stage140/ already exists"; exit 1; }
echo "inputs are on the cluster"
expect "$R/adni/stage105/anchors.csv" 9b483b2b54c1
expect "$R/adni/stage138/freesurfer.csv" c121d1fd11f4
same "$D/causal/stage131/out/score.json" "$R/adni/stage131/score.json"
for f in stage90/panel_check.py stage90/pool_check.py residual.py; do  # as stages 134-139 read them
    remote "test -f $R/$f" || { echo "missing on the cluster: $f"; exit 1; }
    echo "$f is $(remote "sha256sum $R/$f" | cut -c1-12)"
done
remote "test -d $REPO/eval/causal" || { echo "the cluster checkout lacks eval/causal"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage140 $R/adni/stage140 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in resolution_own.py own_parts.py adni_anchors.py shared_measures.py adni_confounding.py job_s140.sh; do
    copy "$S/$f" "$R/stage140/$f"
done
cmd="cd $REPO && bash $D/stage140/job_s140.sh > $D/adni/logs/stage140.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s140.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait_s140.sh is watching in the background (log $S/wait.log)"
fi
