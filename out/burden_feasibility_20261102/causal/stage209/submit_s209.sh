#!/bin/bash
# Stage 209's CPU job (rules in causal/stage209/NOTES.md, written 14 Dec about 14:05 before any result). Run on the PC
# with the user's OK. Nothing per subject is copied by this script: the job reads the code exports, the label tables and
# the two new tables (copied 12:56 with the user's OK) where they are on the cluster. Read-only checks first: the tests
# on the PC, the simulation's sim.json, every input on the cluster (the 1 mm exports against stage 192's checksums, the
# two tables against the PC's), the checkout's stage187/ modules and panel_check.py against the PC's, no score yet, a
# working runai login and no job of this name. Then it copies the code into the checkout's untracked stage209/
# (checksums checked), submits one CPU-only job, burden-s209, and starts wait_s209.sh (its PID in wait.pid). Stage
# 208's submit_s208.sh with the names changed; the tables are stage 208's.
# DRY=1 makes the checks and only prints the copies and the submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s209
S=$D/causal/stage209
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
    "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -m unittest -q "$S/test_incremental209.py" > /dev/null 2>&1 \
    || { echo "stage 209's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
[ -f "$S/sim.json" ] || { echo "no $S/sim.json: the simulation comes first"; exit 1; }
[ "$(sha256sum "$S/subfields208.py" | cut -c1-12)" = 107333f0ee06 ] || { echo "subfields208.py is not stage 208's"; exit 1; }
for f in retrain recross width adni_anchors code_to_code own_parts shared_measures adni_audit adni_confounding edge \
    both_views verify; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
same "$D/panel_check.py" "$R/stage90/panel_check.py"
for f in ADNI_PICSLASHS_14Dec2026.csv ADSP_PHC_PET_Tau_Detailed_14Dec2026.csv; do
    same "new_data_3/$f" "$R/adni/stage208/tables/$f"
done
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for seed in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$seed.npz"
    need="$need stage157/ae96_u20_s$seed/trained.npz stage157/ae192_u20_s$seed/trained.npz"
done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
[ "$(grep -c . "$D/causal/stage192/out/inputs.txt")" = 3 ] || { echo "stage 192's inputs.txt should list three exports"; exit 1; }
while read -r sum name; do
    there=$(remote "sha256sum $R/adni/$name" | cut -c1-64)
    [ "$there" = "$sum" ] || { echo "adni/$name is not the export stage 192 read (${there:0:12} vs ${sum:0:12})"; exit 1; }
    echo "$(basename "$name") matches stage 192's (${sum:0:12})"
done < "$D/causal/stage192/out/inputs.txt"
remote "test ! -e $R/adni/stage209/score.json && test ! -e $R/stage209" \
    || { echo "adni/stage209/score.json or stage209/ already exists"; exit 1; }
echo "inputs are on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage209 $R/adni/stage209 $R/adni/logs"
copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    if [ "${DRY:-0}" != 1 ]; then same "$1" "$2"; fi
}
for f in incremental209.py subfields208.py job_s209.sh; do copy "$S/$f" "$R/stage209/$f"; done
cmd="cd $REPO && bash $D/stage209/job_s209.sh > $D/adni/logs/stage209.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 16G --cpu-memory-limit 32G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s209.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted $JOB; wait_s209.sh is watching in the background (PID $(cat "$S/wait.pid"), log $S/wait.log)"
fi
