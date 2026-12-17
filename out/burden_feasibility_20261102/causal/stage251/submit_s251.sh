#!/bin/bash
# Stage 251 submission (rules in causal/stage251/NOTES.md, written 17 Dec before any run). Only after the user's OK.
# Checks everything first, copies the job scripts, the twin export and the scorer into the checkout's stage251/
# (checksums checked), submits six V100 jobs (burden-s251-{e,p}-s{42,1,2}; the four A100 nodes are excluded as in stages
# 222 and 228, and h1-h3 as the user asked on 17 Dec for stage 246: "dont run it on the h nodes") and starts
# wait_s251.sh, which submits the scoring job and reads the rules. Both arms train with stage 228's trainer copy and
# export with its export228.py, used in place in the checkout's stage228/ and checked by checksum.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage251/submit_s251.sh      # checks only, prints what it would do
# Stage 228's submit_s228.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage251
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
ARMS="E P"
declare -A TAG=([E]=aeenc [P]=aerecon)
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
PYTHONPATH=$S:$D/causal/stage228:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 \
    PYTHONWARNINGS=ignore "$PY" -m unittest -q "$S/test_score251.py" > /dev/null 2>&1 \
    || { echo "stage 251's test_score251.py fails"; exit 1; }
echo "the tests pass on the PC"
[ "$(sha256sum $D/causal/stage228/warm.py | cut -c1-12)" = 9a37181e57fe ] || { echo "the PC's stage228/warm.py changed"; exit 1; }
[ "$(sha256sum $D/causal/stage228/export228.py | cut -c1-12)" = e39d2e2c8bc3 ] || { echo "the PC's export228.py changed"; exit 1; }
grep -q "^copy 9a37181e57fe stage222 1ce1815b5411" $D/causal/stage228/check_copy.txt \
    && grep -q "^CHECK COPY PASSES" $D/causal/stage228/check_copy.txt || { echo "stage 228's check_copy.txt does not pass"; exit 1; }
grep -q "^warm 9a37181e57fe export228 e39d2e2c8bc3 job_train.sh $(sha256sum $S/job_train.sh | cut -c1-12)" $S/check251.txt \
    && grep -q "^CHECK 251 PASSES" $S/check251.txt || { echo "check251.txt does not pass for these files"; exit 1; }
grep -q "^EXPORT PATH PASSES" $S/check_export251.txt || { echo "check_export251.txt does not pass"; exit 1; }
for f in job_train.sh export_twin251.py score251.py; do
    grep -q "^$f $(sha256sum $S/$f | cut -c1-12)" $S/check_export251.txt \
        || { echo "check_export251.txt was not run on this $f"; exit 1; }
done
echo "stage 228's copy check, check251.txt and check_export251.txt pass for these files"
[ "$(remote "sha256sum $R/stage228/warm.py" | cut -c1-12)" = 9a37181e57fe ] || { echo "the cluster's stage228/warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage228/export228.py" | cut -c1-12)" = e39d2e2c8bc3 ] || { echo "the cluster's export228.py changed"; exit 1; }
[ "$(remote "sha256sum $R/warm.py" | cut -c1-12)" = 69506dc92387 ] || { echo "the cluster's warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "adni_width.py changed"; exit 1; }
remote "test ! -e $R/stage90/warm.py" || { echo "stage90/warm.py exists: the export would import it, not the copy"; exit 1; }
remote "test ! -e $R/stage228/reference/flags.txt" || { echo "stage228/reference/flags.txt exists: warm.py would read it"; exit 1; }
same "$D/reference/flags.txt" "$R/reference/flags.txt"
same "$D/code_audit.py" "$R/code_audit.py"
for f in adni_anchors added_value code_to_code biomarker_graph leftover_tests more_labels adni_confounding name_content \
    own_parts shared_measures adni_audit nuisance diagnosis new_labels both_views swap_tests verify width recross edge \
    retrain; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
echo "the cluster's trainer copy, export, adni_width.py, code_audit.py and stage187/ modules are the expected ones"
need="bank_n4_96 stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for s in 42 1 2; do
    need="$need stage150/c512/exports/adni_n4_96_codebatch_predict1_c512_20k_j3_s$s.npz"
    need="$need stage175/ae96_u512_s$s/trained.npz stage175/ae96_u512_s$s/untrained.npz"
    need="$need stage175/ae96_u512_s$s/training.json"
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
for arm in $ARMS; do
    for s in 42 1 2; do
        name=adni_n4_96_codebatch_predict0_c512_20k_j3_${TAG[$arm]}_s$s
        remote "test ! -e $R/adni/runs/$name && test ! -e $R/adni/logs/$name.log" || { echo "$name exists"; exit 1; }
    done
done
remote "test ! -e $R/adni/stage251 && test ! -e $R/stage251" || { echo "adni/stage251 or stage251/ already exists"; exit 1; }
echo "inputs are on the cluster; no stage 251 run exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s251-" <<< "$jobs"; then echo "a burden-s251 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage251 $R/adni/stage251 $R/adni/logs"
for f in job_train.sh export_twin251.py job_s251_score.sh score251.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage251/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage251/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "the job scripts, twin export and scorer copied"
submit() { # NAME ARM SEED
    local cmd="cd $REPO && bash $D/stage251/job_train.sh $2 $3 > $D/adni/logs/stage251_$2_s$3.log 2>&1"
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
}
for arm in $ARMS; do
    for s in 42 1 2; do submit "burden-s251-${arm,,}-s$s" "$arm" "$s"; done
done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s251.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted the six training jobs; wait_s251.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
