#!/bin/bash
# Stage 267 submission (rules in causal/stage267/NOTES.md, written 19 Dec before any run). Only after the user's OK.
# Checks everything first, copies the trainer copy, the VICReg loss, the job scripts and the scorer into the checkout's
# stage267/ (checksums checked), submits twelve V100 jobs (burden-s267-{v,k,w,r}-s{42,1,2}; the four A100 nodes and
# h1-h3 excluded as in stages 251 and 266; 8 CPU cores each, since 16-core requests fill a V100 node's cores before its
# GPUs) and starts wait_s267.sh, which submits the scoring job and reads the rules.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage267/submit_s267.sh      # checks only, prints what it would do
# Stage 266's submit_s266.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage267
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
ARMS="V K W R"
declare -A TAG=([V]=vicreg [K]=ckpt1k [W]=shared [R]=scanonly)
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
    "$PY" -m unittest -q test_vicreg267 test_score267 > /dev/null 2>&1) || { echo "stage 267's tests fail"; exit 1; }
echo "the tests pass on the PC"
WARM=$(sha256sum $S/warm.py | cut -c1-12)
VIC=$(sha256sum $S/vicreg267.py | cut -c1-12)
JOB=$(sha256sum $S/job_train.sh | cut -c1-12)
[ "$(sha256sum $D/causal/stage228/warm.py | cut -c1-12)" = 9a37181e57fe ] || { echo "the PC's stage228/warm.py changed"; exit 1; }
[ "$(sha256sum $D/causal/stage228/export228.py | cut -c1-12)" = e39d2e2c8bc3 ] || { echo "the PC's export228.py changed"; exit 1; }
grep -q "^WARM_SHA=$WARM$" $S/job_train.sh && grep -q "^VIC_SHA=$VIC$" $S/job_train.sh \
    || { echo "job_train.sh does not name this warm.py ($WARM) and vicreg267.py ($VIC)"; exit 1; }
grep -q "^copy $WARM vicreg267 $VIC job_train.sh $JOB " $S/check_copy267.txt \
    && grep -q "^CHECK COPY 267 PASSES" $S/check_copy267.txt \
    || { echo "check_copy267.txt does not pass for these files"; exit 1; }
echo "check_copy267.txt passes for warm.py $WARM, vicreg267.py $VIC, job_train.sh $JOB"
[ "$(remote "sha256sum $R/stage228/warm.py" | cut -c1-12)" = 9a37181e57fe ] || { echo "the cluster's stage228/warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage228/export228.py" | cut -c1-12)" = e39d2e2c8bc3 ] || { echo "the cluster's export228.py changed"; exit 1; }
[ "$(remote "sha256sum $R/warm.py" | cut -c1-12)" = 69506dc92387 ] || { echo "the cluster's warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "adni_width.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage260/seeds260.py" | cut -c1-12)" = 480c0515735c ] || { echo "stage260/seeds260.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage222/memorisation.py" | cut -c1-12)" = ae0cecd5ed06 ] || { echo "memorisation.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage222/seed_stability.py" | cut -c1-12)" = daf32adad324 ] || { echo "seed_stability.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage251/score251.py" | cut -c1-12)" = ed7f0c2d2c2e ] || { echo "stage251/score251.py changed"; exit 1; }
remote "test ! -e $R/stage90/warm.py" || { echo "stage90/warm.py exists: the export would import it, not the copy"; exit 1; }
remote "test ! -e $R/stage267/reference/flags.txt" || { echo "stage267/reference/flags.txt exists"; exit 1; }
remote "test ! -e $R/stage228/reference/flags.txt" || { echo "stage228/reference/flags.txt exists"; exit 1; }
same "$D/reference/flags.txt" "$R/reference/flags.txt"
same "$D/code_audit.py" "$R/code_audit.py"
for f in adni_anchors added_value code_to_code biomarker_graph leftover_tests more_labels adni_confounding name_content \
    own_parts shared_measures adni_audit nuisance diagnosis new_labels both_views swap_tests verify width recross edge \
    retrain; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
echo "the cluster's trainer and export, adni_width.py, the measures, code_audit.py and stage187/ are the expected ones"
need="bank_n4_96/train_t1.npy bank_n4_96/train_flair.npy bank_n4_96/train_t1_res.npy bank_n4_96/train_flair_res.npy"
need="$need bank_n4_96/val_t1.npy bank_n4_96/val_t1_res.npy bank_n4_96/test_t1.npy"
need="$need stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for s in 42 1 2; do
    need="$need stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s.npz"
    need="$need stage251/exports_10k/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s${s}_step10k.npz"
    need="$need stage175/ae96_u512_s$s/trained.npz logs/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s.log"
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
for arm in $ARMS; do
    for s in 42 1 2; do
        name=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_${TAG[$arm]}_s$s
        remote "test ! -e $R/adni/runs/$name && test ! -e $R/adni/logs/$name.log" || { echo "$name exists on the cluster"; exit 1; }
        [ ! -e "$D/runs/$name" ] || { echo "$name exists on the PC"; exit 1; }
    done
done
remote "test ! -e $R/adni/stage267 && test ! -e $R/stage267" || { echo "adni/stage267 or stage267/ already exists"; exit 1; }
echo "inputs are on the cluster; no stage 267 run exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s267-" <<< "$jobs"; then echo "a burden-s267 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage267 $R/adni/stage267 $R/adni/logs"
for f in warm.py vicreg267.py job_train.sh job_s267_score.sh score267.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage267/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage267/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "the trainer copy, the VICReg loss, the job scripts and the scorer copied"
submit() { # NAME ARM SEED
    local cmd="cd $REPO && bash $D/stage267/job_train.sh $2 $3 > $D/adni/logs/stage267_$2_s$3.log 2>&1"
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
}
for arm in $ARMS; do
    for s in 42 1 2; do submit "burden-s267-${arm,,}-s$s" "$arm" "$s"; done
done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s267.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted the twelve training jobs; wait_s267.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
