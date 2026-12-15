#!/bin/bash
# Stages 205 and 206 submission (rules in causal/stage205/NOTES.md and causal/stage206/NOTES.md, written 14 Dec before
# any run). Only after the user's OK. Checks everything first, copies the trainer copy, job scripts and scoring code into
# the checkout's stage205/ (checksums checked), submits twelve A100 jobs (burden-s205-{n,w,d}-s{42,1,2},
# burden-s206-r-s{42,1,2}) and starts wait_s205.sh, which submits the scoring job and reads the rules.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage205/submit_s205.sh      # checks only, prints what it would do
# Stage 202's submit_s202.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage205
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
ARMS="N W D R"
declare -A TAG=([N]=bscale05 [W]=wd01 [D]=hdrop02 [R]=recon)
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
PYTHONPATH=$S:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q "$S/test_remedies.py" > /dev/null 2>&1 || { echo "stage 205's test_remedies.py fails"; exit 1; }
echo "the tests pass on the PC"
copy=$(sha256sum $S/warm.py | cut -c1-12)
[ "$copy" = "$(sha256sum $D/causal/stage206/warm.py | cut -c1-12)" ] || { echo "stage205/ and stage206/warm.py differ"; exit 1; }
grep -q "^copy $copy original 69506dc92387" $S/check_copy.txt && grep -q "^CHECK COPY PASSES" $S/check_copy.txt \
    || { echo "check_copy.txt does not pass for this copy of warm.py ($copy)"; exit 1; }
echo "check_copy.txt passes for warm.py $copy"
[ "$(sha256sum $S/batches.py | cut -c1-12)" = 101e156ede24 ] || { echo "batches.py is not stage 189's"; exit 1; }
[ "$(sha256sum $S/memorisation.py | cut -c1-12)" = ae0cecd5ed06 ] || { echo "memorisation.py is not stage 188's"; exit 1; }
[ "$(sha256sum $S/seed_stability.py | cut -c1-12)" = daf32adad324 ] || { echo "seed_stability.py is not stage 184's"; exit 1; }
[ "$(remote "sha256sum $R/warm.py" | cut -c1-12)" = 69506dc92387 ] || { echo "the cluster's warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "adni_width.py changed"; exit 1; }
remote "test ! -e $R/stage90/warm.py" || { echo "stage90/warm.py exists: the export would import it, not the copy"; exit 1; }
same "$D/code_audit.py" "$R/code_audit.py"
for f in adni_anchors added_value code_to_code biomarker_graph leftover_tests more_labels adni_confounding name_content \
    own_parts shared_measures adni_audit nuisance diagnosis new_labels both_views swap_tests verify width recross edge \
    retrain; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
echo "the cluster's warm.py, adni_width.py, code_audit.py and stage187/ modules are the expected ones"
need="bank_n4_96 stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for s in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"
    need="$need logs/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.log stage175/ae96_u64_s$s/trained.npz"
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
for arm in $ARMS; do
    for s in 42 1 2; do
        name=adni_n4_96_codebatch_predict1_c20_20k_j3_${TAG[$arm]}_s$s
        remote "test ! -e $R/adni/runs/$name && test ! -e $R/adni/logs/$name.log" || { echo "$name exists"; exit 1; }
    done
done
remote "test ! -e $R/adni/stage205 && test ! -e $R/adni/stage206 && test ! -e $R/stage205" \
    || { echo "adni/stage205, adni/stage206 or stage205/ already exists"; exit 1; }
echo "inputs are on the cluster; no stage 205 or 206 run exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s20[56]-" <<< "$jobs"; then echo "a burden-s205 or burden-s206 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage205 $R/adni/stage205 $R/adni/stage206 $R/adni/logs"
for f in warm.py export205.py job_train.sh job_s205_score.sh remedies.py batches.py memorisation.py seed_stability.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage205/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage205/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "the trainer copy, export, job scripts and scoring code copied"
submit() { # NAME ARM SEED
    local cmd="cd $REPO && bash $D/stage205/job_train.sh $2 $3 > $D/adni/logs/stage205_$2_s$3.log 2>&1"
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 \
        --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
}
for arm in $ARMS; do
    stage=205; [ "$arm" = R ] && stage=206
    for s in 42 1 2; do submit "burden-s$stage-${arm,,}-s$s" "$arm" "$s"; done
done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s205.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted the twelve training jobs; wait_s205.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
