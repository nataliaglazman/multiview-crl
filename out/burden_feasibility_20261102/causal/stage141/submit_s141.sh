#!/bin/bash
# Stage 141's part B CPU job (rules in HANDOFF section 6, written 7 Dec about 09:00, before any result). Run on
# the PC with the user's OK. Nothing per subject is copied: the job reads the exports, charts, twins and tables where
# they are on the cluster. Read-only checks first: the pinned modules, the tests on the PC, every input on the
# cluster, no adni/stage141 or stage141/ yet, a working runai login and no job of this name. Then it copies the
# code into the checkout's untracked stage141/ (checksums checked), submits one CPU-only job, burden-s141, and
# starts wait_s141.sh. DRY=1 makes the checks and only prints the copies and the submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s141
S=$D/causal/stage141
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
for pair in adni_anchors.py:da8b2c4ebbc8; do
    IFS=: read -r f want <<< "$pair"
    [ "$(sha256sum "$S/$f" | cut -c1-12)" = "$want" ] || { echo "$f is not the pinned copy"; exit 1; }
done
PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -m unittest -q \
    "$S/test_code_to_code.py" > /dev/null 2>&1 || { echo "stage 141's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
need="bank_n4_64/manifest.csv stage120/trained.npz stage120/untrained.npz"
need="$need stage115b_autoencoder/trained.npz stage115b_autoencoder/untrained.npz"
for seed in 42 1 2; do need="$need stage131/exports/adni_codebatch_predict1_c20_20k_s$seed.npz"; done
need="$need stage90/c2/exports/adni_codebatch_predict1_c16_20k_s2.npz stage90/c3/exports/adni_codebatch_predict1_c32_20k_s1.npz"
for n in c16_20k_s2 c20_20k_s42 c32_20k_s1; do need="$need stage112/floors/adni_codebatch_predict1_$n.npz"; done
need="$need stage90/c2/charts/adni_codebatch_predict1_c16_20k_s2_u11.npz stage90/c/charts/adni_codebatch_predict1_c20_20k_s42_u14.npz"
need="$need stage90/c3/charts/adni_codebatch_predict1_c32_20k_s1_u24.npz"
for key in t1 flair; do
    need="$need bank_n4_64/basis_$key.npz"
    for split in train val test; do need="$need bank_n4_64/${split}_$key.npy"; done
done
for split in train val test; do need="$need bank_n4_64/${split}_ids.npy"; done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
remote "test ! -e $R/adni/stage141 && test ! -e $R/stage141" || { echo "adni/stage141 or stage141/ already exists"; exit 1; }
echo "inputs are on the cluster"
for f in stage90/panel_check.py stage90/pool_check.py residual.py; do  # as stages 134-140 read them
    remote "test -f $R/$f" || { echo "missing on the cluster: $f"; exit 1; }
    echo "$f is $(remote "sha256sum $R/$f" | cut -c1-12)"
done
remote "test -d $REPO/eval/causal" || { echo "the cluster checkout lacks eval/causal"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage141 $R/adni/stage141 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in code_to_code.py adni_anchors.py job_s141.sh; do
    copy "$S/$f" "$R/stage141/$f"
done
cmd="cd $REPO && bash $D/stage141/job_s141.sh > $D/adni/logs/stage141.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s141.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait_s141.sh is watching in the background (log $S/wait.log)"
fi
