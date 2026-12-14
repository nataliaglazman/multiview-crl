#!/bin/bash
# Stage 182's CPU job (rules in causal/stage182/NOTES.md, written 11 Dec before any ADNI result). Run on the PC with the
# user's OK. Nothing per subject is copied: the job reads the code exports where they are on the cluster. Read-only
# checks first: the tests on the PC, every input on the cluster (never seed 42's 1 mm export, which stays unread), no
# adni/stage182 or stage182/ yet, a working runai login and no job of this name. Then it copies the code into the
# checkout's untracked stage182/ (checksums checked), submits one CPU-only job, burden-s182, and starts wait_s182.sh.
# DRY=1 makes the checks and only prints the copies and the submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s182
S=$D/causal/stage182
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
    echo "$(basename "$2") matches (${here:0:12})"
}
PYTHONPATH=$S "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -m unittest -q "$S/test_ica_stability.py" \
    > /dev/null 2>&1 || { echo "stage 182's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
need=""
for seed in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$seed.npz stage157/ae96_u20_s$seed/trained.npz"
done
for seed in 1 2; do need="$need stage157/exports/adni_n4_192_codebatch_predict1_c20_20k_j6_s$seed.npz"; done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
remote "test ! -e $R/adni/stage182 && test ! -e $R/stage182" || { echo "adni/stage182 or stage182/ already exists"; exit 1; }
echo "inputs are on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage182 $R/adni/stage182 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in ica_stability.py job_s182.sh; do copy "$S/$f" "$R/stage182/$f"; done
cmd="cd $REPO && bash $D/stage182/job_s182.sh > $D/adni/logs/stage182.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 4 --cpu-core-limit 8 --cpu-memory-request 8G --cpu-memory-limit 16G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s182.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait_s182.sh is watching in the background (log $S/wait.log)"
fi
