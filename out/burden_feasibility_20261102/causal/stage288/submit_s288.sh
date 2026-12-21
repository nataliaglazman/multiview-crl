#!/bin/bash
# Stage 288 submission (rules in causal/stage288/NOTES.md, written 21 Dec before any run). Only after the user's OK.
# Checks everything first, copies the job scripts, ae_loss288.py and the scorer into the checkout's stage288/ (checksums
# checked), submits eighteen V100 training jobs (burden-s288-c{w}-s{seed}: widths 256 to 8, seeds 42, 1, 2) and one V100
# autoencoder job (burden-s288-ae), the four A100 nodes and h1-h3 excluded as in stages 251, 266 and 267, 8 CPU cores
# each (16-core requests fill a V100 node's cores before its GPUs), and starts wait_s288.sh, which submits the scoring
# job and reads the rules.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage288/submit_s288.sh      # checks only, prints what it would do
# Stage 267's submit_s267.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage288
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
WIDTHS="256 128 64 32 16 8"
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
(cd $S && PYTHONPATH=.:../stage260:../stage222:../stage251:../stage272 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q test_score288 > /dev/null 2>&1) || { echo "stage 288's tests fail"; exit 1; }
echo "the tests pass on the PC"
JOB=$(sha256sum $S/job_train.sh | cut -c1-12)
SCORE=$(sha256sum $S/score288.py | cut -c1-12)
LOSS=$(sha256sum $S/ae_loss288.py | cut -c1-12)
grep -q "^job_train.sh $JOB score288.py $SCORE ae_loss288.py $LOSS " $S/check288.txt \
    && grep -q "^CHECK 288 PASSES" $S/check288.txt \
    || { echo "check288.txt does not pass for these files"; exit 1; }
grep -q "^SCORE_SHA=$SCORE$" $S/job_s288_score.sh || { echo "job_s288_score.sh does not name score288.py $SCORE"; exit 1; }
echo "check288.txt passes for job_train.sh $JOB, score288.py $SCORE, ae_loss288.py $LOSS"
for pair in stage267/warm.py:cee2a4d38d02 stage267/vicreg267.py:db2cf518f12b stage228/warm.py:9a37181e57fe \
    stage228/export228.py:e39d2e2c8bc3 stage175/train_ae.py:d78e55d1917a; do
    f=${pair%%:*}; want=${pair##*:}
    [ "$(sha256sum $D/causal/$f | cut -c1-12)" = "$want" ] || { echo "the PC's $f is not $want"; exit 1; }
    [ "$(remote "sha256sum $R/$f" | cut -c1-12)" = "$want" ] || { echo "the cluster's $f is not $want"; exit 1; }
done
[ "$(remote "sha256sum $R/warm.py" | cut -c1-12)" = 69506dc92387 ] || { echo "the cluster's warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "adni_width.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage260/seeds260.py" | cut -c1-12)" = 480c0515735c ] || { echo "stage260/seeds260.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage222/memorisation.py" | cut -c1-12)" = ae0cecd5ed06 ] || { echo "memorisation.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage222/seed_stability.py" | cut -c1-12)" = daf32adad324 ] || { echo "seed_stability.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage251/score251.py" | cut -c1-12)" = ed7f0c2d2c2e ] || { echo "stage251/score251.py changed"; exit 1; }
remote "test ! -e $R/stage90/warm.py" || { echo "stage90/warm.py exists: the export would import it, not the copy"; exit 1; }
remote "test ! -e $R/stage267/reference/flags.txt && test ! -e $R/stage228/reference/flags.txt" \
    || { echo "a stage copy holds reference/flags.txt"; exit 1; }
same "$D/reference/flags.txt" "$R/reference/flags.txt"
same "$D/code_audit.py" "$R/code_audit.py"
for f in adni_anchors added_value code_to_code biomarker_graph leftover_tests more_labels adni_confounding name_content \
    own_parts shared_measures adni_audit nuisance diagnosis new_labels both_views swap_tests verify width recross edge \
    retrain; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
echo "the cluster's trainer, export, autoencoder trainer, adni_width.py, the measures, code_audit.py and stage187/ are the expected ones"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for split in train val test; do
    need="$need bank_n4_96/${split}_t1.npy bank_n4_96/${split}_flair.npy bank_n4_96/${split}_ids.npy"
done
for s in 42 1 2; do
    run=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s$s
    need="$need stage272/curves/R_s$s.json logs/$run.log logs/stage267_R_s$s.log"
    for k in 2 4 6 8 10 12 14 16 18 20; do need="$need stage272/exports_ckpt/${run}_step${k}k.npz"; done
    for u in 512 64; do
        for f in models.pt trained.npz training.json; do need="$need stage175/ae96_u${u}_s$s/$f"; done
    done
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
listing=$(remote "ls $R/adni/runs $R/adni/logs")
for w in $WIDTHS; do
    for s in 42 1 2; do
        name=adni_n4_96_codebatch_predict0_c${w}_20k_j3_aeenc_scanonly_s$s
        if grep -qE "^$name(\.log)?$" <<< "$listing"; then echo "$name exists on the cluster"; exit 1; fi
        [ ! -e "$D/runs/$name" ] || { echo "$name exists on the PC"; exit 1; }
    done
done
remote "test ! -e $R/adni/stage288 && test ! -e $R/stage288" || { echo "adni/stage288 or stage288/ already exists"; exit 1; }
echo "inputs are on the cluster; no stage 288 run exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s288-" <<< "$jobs"; then echo "a burden-s288 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage288 $R/adni/stage288 $R/adni/logs"
for f in job_train.sh job_ae.sh ae_loss288.py job_s288_score.sh score288.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage288/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage288/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "the job scripts, ae_loss288.py and the scorer copied"
submit() { # NAME COMMAND LOG
    local cmd="cd $REPO && bash $D/stage288/$2 > $D/adni/logs/$3 2>&1"
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
}
for w in $WIDTHS; do
    for s in 42 1 2; do submit "burden-s288-c$w-s$s" "job_train.sh $w $s" "stage288_c${w}_s$s.log"; done
done
submit burden-s288-ae job_ae.sh stage288_ae.log
if [ "${DRY:-0}" != 1 ]; then
    # started from memory (bash -c with the script's text; $0 is then bash, so its cd works from the stage folder):
    # a file landing on wait_s288.sh mid-run cannot change the running watcher (20 Dec, stage 280)
    cd "$S"
    setsid nohup bash -c "$(cat wait_s288.sh)" > wait.log 2>&1 < /dev/null &
    echo $! > wait.pid
    cd - > /dev/null
    echo "submitted nineteen jobs; wait_s288.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
