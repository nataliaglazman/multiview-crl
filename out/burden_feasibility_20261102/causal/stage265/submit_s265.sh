#!/bin/bash
# Stage 265 submission (rules in causal/stage265/NOTES.md, written 18 Dec before any run). Only after the user's OK.
# Checks everything first, copies the job scripts, the trainer copy, the export, the tail share, the finals builder and
# the scorer into the checkout's stage265/ (checksums checked), submits twelve V100 jobs (burden-s265-{t,tr,p,tp}-
# s{42,1,2}, 4 CPU cores requested; the four A100 nodes and h1-h3 excluded as in stage 251) and starts wait_s265.sh,
# which submits the scoring job and reads the rules. E512 is stage 251's, reused.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage265/submit_s265.sh      # checks only, prints what it would do
# Stage 251's submit_s251.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage265
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
ARMS="T Tr P TP"
declare -A RUN=([T]=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_tail [Tr]=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_tailrun
    [P]=adni_n4_96_codebatch_predict1_c512_20k_j3_aeenc [TP]=adni_n4_96_codebatch_predict1_c512_20k_j3_aeenc_tail)
E512=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc
FILES="job_train265.sh warm.py export265.py tailshare265.py finals265.sh job_s265_score.sh score265.py"
EXCLUDE="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d"
EXCLUDE="$EXCLUDE --exclude-node h1 --exclude-node h2 --exclude-node h3"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
for n in h1 h2 h3 dgxa100-a dgxa100-b dgxa100-c dgxa100-d; do
    grep -q -- "--exclude-node $n" <<< "$EXCLUDE" || { echo "the exclusions lack $n"; exit 1; }
done
# the PC: tests, the trainer copy's checksum in the job, the copy check and the export check on these very files
PYTHONPATH=$S:$D/causal/stage260:$D/causal/stage251:$D/causal/stage222:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. \
    OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore "$PY" -m unittest -q "$S/test_score265.py" > /dev/null 2>&1 \
    || { echo "test_score265.py fails"; exit 1; }
echo "the tests pass on the PC"
grep -q "^WARM_SHA=$(sha $S/warm.py)$" $S/job_train265.sh || { echo "job_train265.sh does not name warm.py's checksum"; exit 1; }
grep -q "^EXPORT_SHA=$(sha $S/export265.py)$" $S/job_train265.sh || { echo "job_train265.sh does not name export265.py's"; exit 1; }
grep -q "^copy $(sha $S/warm.py) stage228 9a37181e57fe export265 $(sha $S/export265.py) job_train265.sh $(sha $S/job_train265.sh)" \
    $S/check_copy265.txt && grep -q "^CHECK COPY 265 PASSES" $S/check_copy265.txt \
    || { echo "check_copy265.txt does not pass for these files"; exit 1; }
grep -q "^EXPORT PATH PASSES" $S/check_export265.txt || { echo "check_export265.txt does not pass"; exit 1; }
for f in $FILES; do
    grep -q "^$f $(sha $S/$f)$" $S/check_export265.txt || { echo "check_export265.txt was not run on this $f"; exit 1; }
done
for pair in stage260/seeds260.py:480c0515735c stage260/score260.py:1b4d75bfdf3e stage251/score251.py:ed7f0c2d2c2e \
    stage222/seed_stability.py:daf32adad324 stage222/memorisation.py:ae0cecd5ed06; do
    [ "$(sha $D/causal/${pair%%:*})" = "${pair##*:}" ] || { echo "the PC's ${pair%%:*} is not ${pair##*:}"; exit 1; }
done
echo "the copy check and the export check pass for these files; the reused scorers are the rules' versions"
# the cluster: the modules the jobs import, then the inputs
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "adni_width.py changed"; exit 1; }
remote "test ! -e $R/stage90/warm.py" || { echo "stage90/warm.py exists: the export would import it, not the copy"; exit 1; }
remote "test ! -e $R/stage265/reference" || { echo "stage265/reference exists: warm.py would read it"; exit 1; }
same "$D/reference/flags.txt" "$R/reference/flags.txt"
same "$D/code_audit.py" "$R/code_audit.py"
for f in adni_anchors added_value code_to_code biomarker_graph leftover_tests more_labels adni_confounding name_content \
    own_parts shared_measures adni_audit nuisance diagnosis new_labels both_views swap_tests verify width recross edge \
    retrain; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
for f in stage260/seeds260.py stage260/score260.py stage251/score251.py stage222/seed_stability.py stage222/memorisation.py; do
    same "$D/causal/$f" "$R/$f"
done
same "$D/panel_check.py" "$R/stage90/panel_check.py"
# the score job's path is stage265:stage260:stage251:stage222:stage187:stage90:root; no folder may hold a copy of a
# module that should come from a later one (stage265/ holds warm.py, which the scorer never imports). Copies after a
# module's own folder are never imported; the score job's import check asserts each module's folder again.
shadow=$(remote "cd $R && for pair in score260:stage260 seeds260:stage260 score251:stage251 seed_stability:stage222 \
    memorisation:stage222 retrain:stage187 recross:stage187 width:stage187 adni_anchors:stage187 own_parts:stage187 \
    shared_measures:stage187 code_to_code:stage187 panel_check:stage90 pool_check:stage90 code_audit:root; do \
    m=\${pair%%:*}; home=\${pair#*:}; \
    for dir in stage265 stage260 stage251 stage222 stage187; do \
        [ \$dir = \$home ] && break; test -e \$dir/\$m.py && echo \$dir/\$m.py; done; done; true")
[ -z "$shadow" ] || { echo "a copy would be imported in place of the real module: $shadow"; exit 1; }
echo "the cluster's adni_width.py, code_audit.py, flags, stage187/ modules, panel_check.py and reused scorers are the expected ones; no copy shadows them"
need="bank_n4_96/train_flair.npy bank_n4_96/train_t1.npy bank_n4_96/train_ids.npy stage105/anchors.csv"
need="$need stage138/freesurfer.csv bank_n4_64/manifest.csv"
for s in 42 1 2; do
    need="$need stage251/exports/${E512}_s$s.npz stage251/exports_10k/${E512}_s${s}_step10k.npz"
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
for arm in $ARMS; do
    for s in 42 1 2; do
        name=${RUN[$arm]}_s$s
        remote "test ! -e $R/adni/runs/$name && test ! -e $R/adni/logs/$name.log" || { echo "$name exists"; exit 1; }
    done
done
remote "test ! -e $R/adni/stage265 && test ! -e $R/stage265" || { echo "adni/stage265 or stage265/ already exists"; exit 1; }
echo "inputs are on the cluster; no stage 265 run exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s265-" <<< "$jobs"; then echo "a burden-s265 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage265 $R/adni/stage265 $R/adni/logs"
for f in $FILES; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage265/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage265/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "the job scripts, trainer copy, export, tail share, finals builder and scorer copied"
submit() { # NAME ARM SEED
    local cmd="cd $REPO && bash $D/stage265/job_train265.sh $2 $3 > $D/adni/logs/stage265_$2_s$3.log 2>&1"
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 4 --cpu-core-limit 8 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
}
for arm in $ARMS; do
    for s in 42 1 2; do submit "burden-s265-${arm,,}-s$s" "$arm" "$s"; done
done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s265.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted the twelve training jobs; wait_s265.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
