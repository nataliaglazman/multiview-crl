#!/bin/bash
# Stage 262, check O submission (post hoc; definitions in causal/stage262/NOTES.md "Check O", written 18 Dec 17:15): one
# CPU job, burden-s262-o (8 cores, 16G; not h1-h3). The user's "Run that check" (18 Dec) covers it.
#   bash out/burden_feasibility_20261102/causal/stage262/submit_s262_o.sh
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage262/submit_s262_o.sh    # checks only, prints what it would do
# submit_s262.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage262
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
JOB=burden-s262-o
HNODES="--exclude-node h1 --exclude-node h2 --exclude-node h3"
for n in h1 h2 h3; do grep -q -- "--exclude-node $n" <<< "$HNODES" || { echo "the exclusions lack $n"; exit 1; }; done
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
(cd "$S" && PYTHONPATH=.:../stage244:. OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore "$PY" -m unittest -q test_overlap262.py test_dupcheck262.py \
    test_score262.py > /dev/null 2>&1) || { echo "a stage 262 test fails"; exit 1; }
echo "the tests pass on the PC"
for pair in causal/stage262/score262.py:stage262/score262.py causal/stage262/dupcheck262.py:stage262/dupcheck262.py causal/stage244/score244.py:stage244/score244.py \
    causal/stage107/adni_purepy.py:stage107/adni_purepy.py; do
    same "$D/${pair%%:*}" "$R/${pair#*:}"
done
echo "the cluster's code is the PC's (score262.py and dupcheck262.py are the ones stage 262 and check D ran)"
shadow=$(remote "cd $R && ls stage262/score244.py stage262/adni_purepy.py stage244/adni_purepy.py 2> /dev/null || true")
[ -z "$shadow" ] || { echo "a copy would be imported in place of the real one: $shadow"; exit 1; }
need="bank_n4_64/manifest.csv stage105/anchors.csv stage246/extra/bank/manifest.csv"
for s in train val test; do need="$need bank_n4_96/${s}_ids.npy"; done
for s in 42 1 2; do need="$need stage262/codes/E512_s$s.npz"; done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
remote "test ! -e $R/adni/stage262/overlap.json && test ! -e $R/adni/logs/stage262_o.log" \
    || { echo "check O has already run (adni/stage262/overlap.json or its log exists)"; exit 1; }
if grep -qE "$JOB( |$)" <<< "$jobs"; then echo "$JOB already exists"; exit 1; fi
echo "inputs are on the cluster; check O has not run; checks passed"
for f in job_s262_o.sh overlap262.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage262/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage262/$f"; fi
done
cmd="cd $REPO && bash $D/stage262/job_s262_o.sh > $D/adni/logs/stage262_o.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $HNODES \
    --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 16G --cpu-memory-limit 32G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s262_o.sh" > "$S/wait_o.log" 2>&1 &
    echo $! > "$S/wait_o.pid"
    echo "submitted $JOB; wait_s262_o.sh (PID $(cat "$S/wait_o.pid")) is watching (log $S/wait_o.log)"
fi
