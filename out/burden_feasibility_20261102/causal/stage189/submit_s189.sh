#!/bin/bash
# Stage 189's four A100 training jobs (rules in causal/stage189/NOTES.md; the user said "Yes, draft it", 11 Dec). Run on
# the PC with the user's OK. Read-only checks first: stage 189's tests pass on the PC; its copies of memorisation.py and
# seed_stability.py are stages 188's and 184's; the cluster's warm.py and adni_width.py are stage 131's (hashes); the 2 mm
# bank, stage 131's three exports and logs and stage 175's three 64-unit autoencoders exist; no run, export or folder
# of stage 189's names; a working runai login and no burden-s189 job. Then it copies the job scripts and the scoring code
# into the checkout's untracked stage189/ (checksums checked), submits burden-s189-uniform-s{42,1,2} and
# burden-s189-replica-s42, and starts wait_s189.sh (PID in wait.pid), which submits the CPU scoring job,
# burden-s189-score, once all four exports exist. DRY=1 makes the checks and only prints the rest. Stage 187's.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage189
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
    echo "$(basename "$2") matches (${here:0:12})"
}
PYTHONPATH=$S PYTHONWARNINGS=ignore "$PY" -m unittest -q test_batches > /dev/null 2>&1 \
    || { echo "stage 189's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
[ "$(sha256sum $S/memorisation.py | cut -c1-12)" = ae0cecd5ed06 ] || { echo "memorisation.py is not stage 188's"; exit 1; }
[ "$(sha256sum $S/seed_stability.py | cut -c1-12)" = daf32adad324 ] || { echo "seed_stability.py is not stage 184's"; exit 1; }
[ "$(remote "sha256sum $R/warm.py" | cut -c1-12)" = 69506dc92387 ] || { echo "the cluster's warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "adni_width.py changed"; exit 1; }
remote "test -d $R/adni/bank_n4_96" || { echo "missing the 2 mm bank adni/bank_n4_96"; exit 1; }
for s in 42 1 2; do
    for f in stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz \
        logs/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.log stage175/ae96_u64_s$s/trained.npz; do
        remote "test -f $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }
    done
    remote "test ! -e $R/adni/runs/adni_n4_96_uniform_predict1_c20_20k_j3_s$s" || { echo "uniform s$s exists"; exit 1; }
done
remote "test ! -e $R/adni/runs/adni_n4_96_codebatch_predict1_c20_20k_j3_r189_s42" || { echo "the replica exists"; exit 1; }
remote "test ! -e $R/adni/stage189 && test ! -e $R/stage189" || { echo "adni/stage189 or stage189/ already exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -q "burden-s189-" <<< "$jobs"; then echo "a burden-s189 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage189 $R/adni/stage189 $R/adni/logs"
for f in job_s189.sh job_s189_score.sh batches.py memorisation.py seed_stability.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage189/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage189/$f"; fi
done
submit() { # NAME ARM SEED
    local cmd="cd $REPO && bash $D/stage189/job_s189.sh $2 $3 > $D/adni/logs/stage189_$2_s$3.log 2>&1"
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 \
        --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
}
for s in 42 1 2; do submit "burden-s189-uniform-s$s" uniform "$s"; done
submit burden-s189-replica-s42 replica 42
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s189.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted the four stage 189 training jobs; wait_s189.sh is watching (log $S/wait.log)"
fi
