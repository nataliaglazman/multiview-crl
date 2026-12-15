#!/bin/bash
# Stage 207's CPU job (rules in causal/stage207/NOTES.md, written 14 Dec about 11:15 before any result). Run on the PC
# with the user's OK. Nothing per subject is copied: the job reads the code exports and label tables where they are on
# the cluster. Read-only checks first: the tests on the PC, the simulation's sim.json, every input on the cluster (the
# 1 mm exports' checksums as stage 192 recorded them), the checkout's stage187/ label modules against the PC's, no
# adni/stage207 or stage207/ yet, a working runai login and no job of this name. Then it copies the code into the
# checkout's untracked stage207/ (checksums checked), submits one CPU-only job, burden-s207, and starts wait_s207.sh
# (its PID in wait.pid). Stage 188's submit_s188.sh with the names changed.
# DRY=1 makes the checks and only prints the copies and the submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s207
S=$D/causal/stage207
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
    echo "$(basename "$2") matches (${here:0:12})"
}
PYTHONPATH=$S:$D/causal/stage187 OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore \
    "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -m unittest -q "$S/test_resolution207.py" > /dev/null 2>&1 \
    || { echo "stage 207's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
[ -f "$S/sim.json" ] || { echo "no $S/sim.json: the simulation comes first"; exit 1; }
[ "$(sha256sum "$S/memorisation.py" | cut -c1-12)" = ae0cecd5ed06 ] || { echo "memorisation.py is not stage 188's"; exit 1; }
for f in adni_anchors adni_audit own_parts shared_measures adni_confounding; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for seed in 42 1 2; do need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$seed.npz"; done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
while read -r sum name; do
    there=$(remote "sha256sum $R/adni/$name" < /dev/null | cut -c1-64)  # ssh would read the loop's lines
    [ "$there" = "$sum" ] || { echo "adni/$name is not the export stage 192 read (${there:0:12} vs ${sum:0:12})"; exit 1; }
    echo "$(basename "$name") matches stage 192's (${sum:0:12})"
done < "$D/causal/stage192/out/inputs.txt"
[ "$(grep -c . "$D/causal/stage192/out/inputs.txt")" = 3 ] || { echo "stage 192's inputs.txt should list three exports"; exit 1; }
remote "test ! -e $R/adni/stage207 && test ! -e $R/stage207" || { echo "adni/stage207 or stage207/ already exists"; exit 1; }
echo "inputs are on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage207 $R/adni/stage207 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in resolution207.py memorisation.py job_s207.sh; do copy "$S/$f" "$R/stage207/$f"; done
cmd="cd $REPO && bash $D/stage207/job_s207.sh > $D/adni/logs/stage207.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 4 --cpu-core-limit 8 --cpu-memory-request 8G --cpu-memory-limit 16G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s207.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted $JOB; wait_s207.sh is watching in the background (PID $(cat "$S/wait.pid"), log $S/wait.log)"
fi
