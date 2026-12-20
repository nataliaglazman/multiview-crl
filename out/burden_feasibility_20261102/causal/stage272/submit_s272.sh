#!/bin/bash
# Stage 272 submission (rules in causal/stage272/NOTES.md, written 19 Dec before any export). Only after the user's OK.
# Checks everything first, copies the job script and the scorer into the checkout's stage272/ (checksums checked),
# submits one CPU job (burden-s272: thirty exports of stage 267's R checkpoints, then the scoring; h1-h3 excluded as for
# stage 267's scoring job) and starts wait_s272.sh, which copies back the aggregates and reads the rules.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage272/submit_s272.sh      # checks only, prints what it would do
# Stage 267's submit_s267.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage272
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
RRUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
(cd $S && PYTHONPATH=.:../stage260:../stage222:../stage251 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q test_score272 > /dev/null 2>&1) || { echo "stage 272's tests fail"; exit 1; }
echo "the tests pass on the PC"
SCORE=$(sha256sum $S/score272.py | cut -c1-12)
grep -q "^SCORE_SHA=$SCORE$" $S/job_s272.sh || { echo "job_s272.sh does not name this score272.py ($SCORE)"; exit 1; }
bash -n $S/job_s272.sh || { echo "job_s272.sh does not parse"; exit 1; }
echo "job_s272.sh names score272.py $SCORE"
[ "$(remote "sha256sum $R/stage228/warm.py" | cut -c1-12)" = 9a37181e57fe ] || { echo "the cluster's stage228/warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage228/export228.py" | cut -c1-12)" = e39d2e2c8bc3 ] || { echo "the cluster's export228.py changed"; exit 1; }
[ "$(remote "sha256sum $R/warm.py" | cut -c1-12)" = 69506dc92387 ] || { echo "the cluster's warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "adni_width.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage260/seeds260.py" | cut -c1-12)" = 480c0515735c ] || { echo "stage260/seeds260.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage222/memorisation.py" | cut -c1-12)" = ae0cecd5ed06 ] || { echo "memorisation.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage222/seed_stability.py" | cut -c1-12)" = daf32adad324 ] || { echo "seed_stability.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage251/score251.py" | cut -c1-12)" = ed7f0c2d2c2e ] || { echo "stage251/score251.py changed"; exit 1; }
remote "test ! -e $R/stage90/warm.py" || { echo "stage90/warm.py exists: the export would import it, not the copy"; exit 1; }
remote "test ! -e $R/stage228/reference/flags.txt" || { echo "stage228/reference/flags.txt exists"; exit 1; }
same "$D/reference/flags.txt" "$R/reference/flags.txt"
same "$D/code_audit.py" "$R/code_audit.py"
for f in adni_anchors added_value code_to_code biomarker_graph leftover_tests more_labels adni_confounding name_content \
    own_parts shared_measures adni_audit nuisance diagnosis new_labels both_views swap_tests verify width recross edge \
    retrain; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
echo "the cluster's export, adni_width.py, the measures, code_audit.py and stage187/ are the expected ones"
need="bank_n4_96/train_t1.npy bank_n4_96/train_flair.npy bank_n4_96/val_t1.npy bank_n4_96/val_flair.npy"
need="$need bank_n4_96/test_t1.npy bank_n4_96/test_flair.npy"
need="$need bank_n4_96/train_ids.npy bank_n4_96/val_ids.npy bank_n4_96/test_ids.npy"
need="$need stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for s in 42 1 2; do
    need="$need stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s.npz"
    need="$need stage175/ae96_u512_s$s/trained.npz runs/$RRUN$s/report.json logs/$RRUN$s.log"
    need="$need stage267/exports/$RRUN$s.npz stage267/exports_10k/$RRUN${s}_step10k.npz stage267/DONE_R_s$s"
    for step in 02000 04000 06000 08000 10000 12000 14000 16000 18000 20000; do
        need="$need runs/$RRUN$s/model_$step.pt"
    done
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
remote "test ! -e $R/adni/stage272 && test ! -e $R/stage272" || { echo "adni/stage272 or stage272/ already exists"; exit 1; }
echo "R's thirty checkpoints, reports and logs, stage 267's R exports and the other inputs are on the cluster; no stage 272 folder exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s272" <<< "$jobs"; then echo "a burden-s272 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage272 $R/adni/stage272 $R/adni/logs"
for f in job_s272.sh score272.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage272/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage272/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "the job script and the scorer copied"
cmd="cd $REPO && bash $D/stage272/job_s272.sh > $D/adni/logs/stage272.log 2>&1"
run remote "runai training standard submit burden-s272 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    setsid nohup bash "$S/wait_s272.sh" > "$S/wait.log" 2>&1 < /dev/null &
    echo $! > "$S/wait.pid"
    echo "submitted burden-s272; wait_s272.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
