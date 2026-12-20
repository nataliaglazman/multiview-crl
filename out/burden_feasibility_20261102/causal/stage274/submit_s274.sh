#!/bin/bash
# Stage 274 submission (rules in causal/stage274/NOTES.md, written 20 Dec before any run). Only after the user's OK.
# Checks everything first, copies the trainer copy, the export, the job scripts and the scorer into the checkout's
# stage274/ (checksums checked), submits six V100 jobs (burden-s274-{g,s}-s{42,1,2}; the four A100 nodes and h1-h3
# excluded as in stages 251, 266 and 267; 8 CPU cores each, since 16-core requests fill a V100 node's cores before its
# GPUs) and starts wait_s274.sh, which submits the scoring job and reads the rules.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage274/submit_s274.sh      # checks only, prints what it would do
# Stage 267's submit_s267.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage274
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
BASE=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly
EXCLUDE="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d"
EXCLUDE="$EXCLUDE --exclude-node h1 --exclude-node h2 --exclude-node h3"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
for n in h1 h2 h3 dgxa100-a dgxa100-b dgxa100-c dgxa100-d; do
    grep -q -- "--exclude-node $n" <<< "$EXCLUDE" || { echo "the exclusions lack $n"; exit 1; }
done
(cd $S && PYTHONPATH=.:../stage260:../stage222:../stage251 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q test_score274 > /dev/null 2>&1) || { echo "stage 274's tests fail"; exit 1; }
echo "the tests pass on the PC"
WARM=$(sha256sum $S/warm.py | cut -c1-12)
EXPORT=$(sha256sum $S/export274.py | cut -c1-12)
JOB=$(sha256sum $S/job_train.sh | cut -c1-12)
grep -q "^WARM_SHA=$WARM$" $S/job_train.sh && grep -q "^EXPORT_SHA=$EXPORT$" $S/job_train.sh \
    || { echo "job_train.sh does not name this warm.py ($WARM) and export274.py ($EXPORT)"; exit 1; }
grep -q "^copy $WARM export274 $EXPORT job_train.sh $JOB " $S/check_copy274.txt \
    && grep -q "^CHECK COPY 274 PASSES" $S/check_copy274.txt \
    || { echo "check_copy274.txt does not pass for these files"; exit 1; }
echo "check_copy274.txt passes for warm.py $WARM, export274.py $EXPORT, job_train.sh $JOB"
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
echo "the cluster's warm.py, adni_width.py, the measures, code_audit.py and stage187/ are the expected ones"
need="bank_n4_96/train_t1.npy bank_n4_96/train_flair.npy bank_n4_96/val_t1.npy bank_n4_96/val_flair.npy"
need="$need bank_n4_96/test_t1.npy bank_n4_96/test_flair.npy"
need="$need stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for s in 42 1 2; do
    need="$need stage267/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s$s.npz"
    need="$need stage267/exports_10k/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s${s}_step10k.npz"
    need="$need stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s.npz"
    need="$need stage175/ae96_u512_s$s/trained.npz"
    need="$need logs/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s$s.log"
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
for s in 42 1 2; do
    for tag in grid3 shared; do
    name=${BASE}_${tag}_s$s
    remote "test ! -e $R/adni/runs/$name && test ! -e $R/adni/logs/$name.log" || { echo "$name exists on the cluster"; exit 1; }
    done
done
remote "test ! -e $R/adni/stage274 && test ! -e $R/stage274" || { echo "adni/stage274 or stage274/ already exists"; exit 1; }
echo "inputs are on the cluster; no stage 274 run exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s274-" <<< "$jobs"; then echo "a burden-s274 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir $R/stage274 && mkdir $R/adni/stage274 && mkdir -p $R/adni/logs"
for f in warm.py export274.py job_train.sh job_s274_score.sh score274.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage274/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage274/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "the trainer copy, the export, the job scripts and the scorer copied"
submit() { # NAME ARM SEED
    local cmd="cd $REPO && bash $D/stage274/job_train.sh $2 $3 > $D/adni/logs/stage274_${2}_s$3.log 2>&1"
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
}
for arm in G S; do
    for s in 42 1 2; do submit "burden-s274-${arm,,}-s$s" "$arm" "$s"; done
done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s274.sh" </dev/null > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted the six training jobs; wait_s274.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
