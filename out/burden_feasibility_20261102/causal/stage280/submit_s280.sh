#!/bin/bash
# Stage 280 submission (rules in causal/stage280/NOTES.md, written 20 Dec before any export). Only after the user's OK.
# Checks everything first, copies the job script and the scorer into the checkout's stage280/ (checksums checked),
# submits one CPU job (burden-s280: thirty exports of stage 274's G checkpoints, then the scoring; h1-h3 excluded as for
# stage 272's job) and starts wait_s280.sh, which copies back the aggregates and reads the rules.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage280/submit_s280.sh      # checks only, prints what it would do
# Stage 272's submit_s272.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage280
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
GRUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_grid3_s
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
    "$PY" -m unittest -q test_score280 > /dev/null 2>&1) || { echo "stage 280's tests fail"; exit 1; }
echo "the tests pass on the PC"
SCORE=$(sha256sum $S/score280.py | cut -c1-12)
grep -q "^SCORE_SHA=$SCORE$" $S/job_s280.sh || { echo "job_s280.sh does not name this score280.py ($SCORE)"; exit 1; }
bash -n $S/job_s280.sh || { echo "job_s280.sh does not parse"; exit 1; }
echo "job_s280.sh names score280.py $SCORE"
[ "$(remote "sha256sum $R/stage274/warm.py" | cut -c1-12)" = e881358e74d9 ] || { echo "the cluster's stage274/warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage274/export274.py" | cut -c1-12)" = 9be5c7821dcb ] || { echo "the cluster's export274.py changed"; exit 1; }
[ "$(remote "sha256sum $R/warm.py" | cut -c1-12)" = 69506dc92387 ] || { echo "the cluster's warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "adni_width.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage260/seeds260.py" | cut -c1-12)" = 480c0515735c ] || { echo "stage260/seeds260.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage222/memorisation.py" | cut -c1-12)" = ae0cecd5ed06 ] || { echo "memorisation.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage222/seed_stability.py" | cut -c1-12)" = daf32adad324 ] || { echo "seed_stability.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage251/score251.py" | cut -c1-12)" = ed7f0c2d2c2e ] || { echo "stage251/score251.py changed"; exit 1; }
remote "test ! -e $R/stage90/warm.py" || { echo "stage90/warm.py exists: the export would import it, not the copy"; exit 1; }
remote "test ! -e $R/stage274/reference/flags.txt" || { echo "stage274/reference/flags.txt exists"; exit 1; }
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
declare -A RSTOP=([42]=8 [1]=16 [2]=8)
for s in 42 1 2; do
    need="$need stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s.npz"
    need="$need stage175/ae96_u512_s$s/trained.npz runs/$GRUN$s/report.json logs/$GRUN$s.log logs/stage274_G_s$s.log"
    need="$need stage274/exports/$GRUN$s.npz stage274/exports_10k/$GRUN${s}_step10k.npz stage274/DONE_G_s$s"
    need="$need stage272/exports_ckpt/$RRUN${s}_step${RSTOP[$s]}k.npz"
    for step in 02000 04000 06000 08000 10000 12000 14000 16000 18000 20000; do
        need="$need runs/$GRUN$s/model_$step.pt"
    done
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
remote "test ! -e $R/adni/stage280 && test ! -e $R/stage280" || { echo "adni/stage280 or stage280/ already exists"; exit 1; }
echo "G's thirty checkpoints, reports and logs, stage 274's G exports, stage 272's R_stop exports and the other inputs are on the cluster; no stage 280 folder exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s280" <<< "$jobs"; then echo "a burden-s280 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage280 $R/adni/stage280 $R/adni/logs"
for f in job_s280.sh score280.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage280/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage280/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "the job script and the scorer copied"
cmd="cd $REPO && bash $D/stage280/job_s280.sh > $D/adni/logs/stage280.log 2>&1"
run remote "runai training standard submit burden-s280 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    setsid nohup bash "$S/wait_s280.sh" > "$S/wait.log" 2>&1 < /dev/null &
    echo $! > "$S/wait.pid"
    echo "submitted burden-s280; wait_s280.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
