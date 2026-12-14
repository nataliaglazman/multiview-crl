#!/bin/bash
# Stage 184's CPU job (rules in causal/stage184/NOTES.md, written 11 Dec before any result on real codes). Run on the PC
# with the user's OK. Nothing per subject is copied: the job reads the code exports where they are on the cluster.
# Read-only checks first: the tests on the PC, every input on the cluster (never seed 42's 1 mm export, which stays
# unread), no adni/stage184 or stage184/ yet, a working runai login and no job of this name. Then it copies the code
# into the checkout's untracked stage184/ (checksums checked), submits one CPU-only job, burden-s184, and starts
# wait_s184.sh. DRY=1 makes the checks and only prints the copies and the submission. Stage 182's submit_s182.sh.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s184
S=$D/causal/stage184
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
    echo "$(basename "$2") matches (${here:0:12})"
}
PYTHONPATH=$S:$D:out/regional_pilot_20261028/shim:. PYTHONWARNINGS=ignore "$PY" -m unittest -q test_seed_stability \
    > /dev/null 2>&1 || { echo "stage 184's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
need=$(PYTHONPATH=$S "$PY" -c "import seed_stability as S
for paths in S.adni_paths('').values():
    for p in paths.values(): print(str(p).lstrip('/'))")
grep -q 'ae192_u20_s42' <<< "$need" || { echo "the input list lacks the 1 mm autoencoder seed 42"; exit 1; }
if grep -q 'adni_n4_192_codebatch_predict1_c20_20k_j6_s42' <<< "$need"; then echo "seed 42's 1 mm export is listed"; exit 1; fi
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
echo "inputs are on the cluster ($(wc -w <<< "$need") files)"
remote "test ! -e $R/adni/stage184 && test ! -e $R/stage184" || { echo "adni/stage184 or stage184/ already exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage184 $R/adni/stage184 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in seed_stability.py job_s184.sh; do copy "$S/$f" "$R/stage184/$f"; done
cmd="cd $REPO && bash $D/stage184/job_s184.sh > $D/adni/logs/stage184.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 8G --cpu-memory-limit 16G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s184.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted $JOB; wait_s184.sh is watching in the background (log $S/wait.log)"
fi
