#!/bin/bash
# Stage 276's preparation job (rules in causal/stage276/NOTES.md, written 20 Dec before any run). Only after the user's
# OK. Checks first, copies prep276.py, job_prep276.sh and warm.py into the checkout's stage276/ (checksums checked),
# submits one Run:ai CPU job (burden-s276-prep: multiview-crl image, 16-32 cores, not on h1-h3) and starts
# wait_prep276.sh, which fetches prep.json (aggregates only) and reads gates N and O.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage276/submit_prep276.sh      # checks only
#   AUTO_TRAIN=1 bash ...   # the watcher records gate E and runs submit_s276.sh if every prep gate passes
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage276
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
IMAGE=aicregistry:5000/nglazman:multiview-crl
EXCLUDE="--exclude-node h1 --exclude-node h2 --exclude-node h3"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
(cd $S && PYTHONPATH=.:../stage246:../..:../../../regional_pilot_20261028/shim:../../../.. OMP_NUM_THREADS=4 \
    PYTHONWARNINGS=ignore "$PY" -m unittest -q test_prep276 > /dev/null 2>&1) || { echo "test_prep276 fails"; exit 1; }
echo "test_prep276 passes on the PC"
PREP=$(sha256sum $S/prep276.py | cut -c1-12)
WARM=$(sha256sum $S/warm.py | cut -c1-12)
grep -q "= $PREP \] || finish \"FAILED: prep276.py" $S/job_prep276.sh \
    && grep -q "= $WARM \] || finish \"FAILED: warm.py" $S/job_prep276.sh \
    || { echo "job_prep276.sh does not name this prep276.py ($PREP) and warm.py ($WARM)"; exit 1; }
grep -q "^WARM_SHA=$WARM$" $S/job_train.sh || { echo "job_train.sh does not name warm.py $WARM"; exit 1; }
[ "$(remote "sha256sum $R/stage246/extra246.py" | cut -c1-12)" = 4a3cecda7629 ] || { echo "stage246/extra246.py changed"; exit 1; }
[ "$(remote "sha256sum $R/adni_bank.py" | cut -c1-12)" = b7caf3756144 ] || { echo "adni_bank.py changed"; exit 1; }
same "$D/causal/stage246/extra246.py" "$R/stage246/extra246.py"
remote "test -d /nfs/home/nglazman/.pyuser/py312/lib/python3.12/site-packages/SimpleITK" \
    || { echo "the user site lacks SimpleITK"; exit 1; }
echo "the cluster's extra246.py, adni_bank.py and SimpleITK are the expected ones"
need="stage246/extra/selection.csv stage246/extra/bank/bank_meta.json stage246/extra/bank/manifest.csv"
need="$need stage246/extra/bank/train_t1.npy stage246/extra/bank/train_flair.npy stage246/extra/bank/train_ids.npy"
need="$need bank_n4_192/bank_meta.json"
for split in train val test; do need="$need bank_n4_96/${split}_t1.npy"; done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
remote "test ! -e $R/adni/stage276 && test ! -e $R/stage276" || { echo "adni/stage276 or stage276/ already exists"; exit 1; }
echo "inputs are on the cluster; no stage 276 folder exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s276-" <<< "$jobs"; then echo "a burden-s276 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir $R/stage276 && mkdir -p $R/adni/stage276/logs"
for f in prep276.py job_prep276.sh warm.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage276/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage276/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "prep276.py, job_prep276.sh and warm.py copied"
cmd="cd $REPO && bash $D/stage276/job_prep276.sh 16 > $D/adni/stage276/logs/prep.log 2>&1"
run remote "runai training standard submit burden-s276-prep --project nglazman --image $IMAGE --run-as-user --large-shm \
    $EXCLUDE --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    AUTO_TRAIN=${AUTO_TRAIN:-0} nohup bash "$S/wait_prep276.sh" </dev/null > "$S/wait_prep.log" 2>&1 &
    echo $! > "$S/wait_prep.pid"
    echo "submitted burden-s276-prep; wait_prep276.sh (PID $(cat "$S/wait_prep.pid"), AUTO_TRAIN=${AUTO_TRAIN:-0})" \
        "is watching (log $S/wait_prep.log)"
fi
