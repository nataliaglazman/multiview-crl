#!/bin/bash
# Stage 196's six A100 training jobs (rules in causal/stage196/NOTES.md; the user said "Let's write and run stage 1 and
# 2", 13 Dec). Run on the PC. Read-only checks first: stage 196's tests pass on the PC; its copies of batches.py,
# memorisation.py and seed_stability.py are stage 189's; the cluster's warm.py and adni_width.py are stage 131's (hashes)
# and its stage187/ modules are the PC's; the 2 mm bank, stage 131's three exports and logs, stage 175's three 64-unit
# autoencoders and the FreeSurfer tables exist; no run, export or folder of stage 196's names; a working runai login and
# no burden-s196 job. Then it copies the job scripts and the scoring code into the checkout's untracked stage196/
# (checksums checked), submits burden-s196-{moves,tau}-s{42,1,2}, and starts wait_s196.sh (PID in wait.pid), which
# submits the CPU scoring job, burden-s196-score, once the training jobs end. DRY=1 makes the checks and only prints the
# rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage196
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
PYTHONPATH=$S:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q "$S/test_remedies.py" > /dev/null 2>&1 || { echo "stage 196's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
[ "$(sha256sum $S/batches.py | cut -c1-12)" = 101e156ede24 ] || { echo "batches.py is not stage 189's"; exit 1; }
[ "$(sha256sum $S/memorisation.py | cut -c1-12)" = ae0cecd5ed06 ] || { echo "memorisation.py is not stage 188's"; exit 1; }
[ "$(sha256sum $S/seed_stability.py | cut -c1-12)" = daf32adad324 ] || { echo "seed_stability.py is not stage 184's"; exit 1; }
[ "$(remote "sha256sum $R/warm.py" | cut -c1-12)" = 69506dc92387 ] || { echo "the cluster's warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "adni_width.py changed"; exit 1; }
for f in adni_anchors added_value code_to_code biomarker_graph leftover_tests more_labels adni_confounding name_content \
    own_parts shared_measures adni_audit nuisance diagnosis new_labels both_views swap_tests verify width recross edge \
    retrain; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
echo "the cluster's warm.py, adni_width.py and stage187/ modules are the expected ones"
need="bank_n4_96 stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for s in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"
    need="$need logs/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.log stage175/ae96_u64_s$s/trained.npz"
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
for s in 42 1 2; do
    for run in adni_n4_96_codebatch_predict1_c20_20k_j6_s$s adni_n4_96_codebatch_predict1_c20_20k_j3_tau03_s$s; do
        remote "test ! -e $R/adni/runs/$run && test ! -e $R/adni/logs/$run.log" || { echo "$run exists"; exit 1; }
    done
done
remote "test ! -e $R/adni/stage196 && test ! -e $R/stage196" || { echo "adni/stage196 or stage196/ already exists"; exit 1; }
echo "inputs are on the cluster; no stage 196 run exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -q "burden-s196-" <<< "$jobs"; then echo "a burden-s196 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage196 $R/adni/stage196 $R/adni/logs"
for f in job_s196.sh job_s196_score.sh remedies.py batches.py memorisation.py seed_stability.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage196/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage196/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "the job scripts and scoring code copied"
submit() { # NAME ARM SEED
    local cmd="cd $REPO && bash $D/stage196/job_s196.sh $2 $3 > $D/adni/logs/stage196_$2_s$3.log 2>&1"
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 \
        --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
}
for arm in moves tau; do
    for s in 42 1 2; do submit "burden-s196-$arm-s$s" "$arm" "$s"; done
done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s196.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted the six stage 196 training jobs; wait_s196.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
