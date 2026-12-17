#!/bin/bash
# Stage 231's CPU job (rules in causal/stage231/NOTES.md, written 16 Dec 11:35 before any result). Run on the PC with
# the user's OK. Nothing per subject is copied by this script: the job reads the code exports and stage 208's tables
# where they are on the cluster. Read-only checks first: the tests on the PC, the simulation's sim.json (64 units), stage
# 209's two modules at their checksums, every 20-unit input and table against stage 209's inputs.txt, stage 210's three
# exports against the sha256 wait_s210.sh logged, the other 64-unit codes present, the checkout's stage187/ modules and
# panel_check.py against the PC's, no score yet, a working runai login and no job of this name. Then it copies the code
# into the checkout's untracked stage231/ (checksums checked), submits one CPU-only job, burden-s231, and starts
# wait_s231.sh (its PID in wait.pid). Stage 209's submit_s209.sh adapted.
# DRY=1 makes the checks and only prints the copies and the submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s231
S=$D/causal/stage231
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@" < /dev/null; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
    echo "$(basename "$2") matches (${here:0:12})"
}
PYTHONPATH=$S:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore \
    "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -m unittest -q "$S/test_score231.py" > /dev/null 2>&1 \
    || { echo "stage 231's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
[ -f "$S/sim.json" ] || { echo "no $S/sim.json: the simulation comes first"; exit 1; }
grep -q '"units": 64' "$S/sim.json" || { echo "sim.json is not the 64-unit simulation"; exit 1; }
[ "$(sha256sum "$S/incremental209.py" | cut -c1-12)" = 4c6585a134c4 ] || { echo "incremental209.py is not stage 209's"; exit 1; }
[ "$(sha256sum "$S/subfields208.py" | cut -c1-12)" = 107333f0ee06 ] || { echo "subfields208.py is not stage 208's"; exit 1; }
for f in retrain recross width adni_anchors code_to_code own_parts shared_measures adni_audit adni_confounding edge \
    both_views verify; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
same "$D/panel_check.py" "$R/stage90/panel_check.py"
n=$(grep -c . "$D/causal/stage209/inputs.txt")
[ "$n" = 14 ] || { echo "stage 209's inputs.txt should list 14 inputs, not $n"; exit 1; }
while read -r sum name; do
    there=$(remote "sha256sum $R/adni/$name" | cut -c1-64)
    [ "$there" = "$sum" ] || { echo "adni/$name is not what stage 209 read (${there:0:12} vs ${sum:0:12})"; exit 1; }
done < "$D/causal/stage209/inputs.txt"
echo "the 20-unit codes and both tables are what stage 209 read (14 files)"
for pair in 42:62a7462e1162 1:81a76ce5dc64 2:6a056b98c51f; do
    IFS=: read -r seed want <<< "$pair"
    f=stage210/exports/adni_n4_192_codebatch_predict1_c64_20k_j6_s$seed.npz
    there=$(remote "sha256sum $R/adni/$f" | cut -c1-12)
    [ "$there" = "$want" ] || { echo "adni/$f is ${there:-missing}, not the export wait_s210.sh checked ($want)"; exit 1; }
done
echo "stage 210's three exports are the ones wait_s210.sh checked"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for seed in 42 1 2; do
    need="$need stage150/c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s$seed.npz"
    need="$need stage175/ae96_u64_s$seed/trained.npz stage180/ae192_u64_s$seed/trained.npz"
done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
remote "test ! -e $R/adni/stage231/score.json && test ! -e $R/stage231" \
    || { echo "adni/stage231/score.json or stage231/ already exists"; exit 1; }
echo "inputs are on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage231 $R/adni/stage231 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in score231.py incremental209.py subfields208.py job_s231.sh; do copy "$S/$f" "$R/stage231/$f"; done
cmd="cd $REPO && bash $D/stage231/job_s231.sh > $D/adni/logs/stage231.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 16G --cpu-memory-limit 32G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s231.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted $JOB; wait_s231.sh is watching in the background (PID $(cat "$S/wait.pid"), log $S/wait.log)"
fi
