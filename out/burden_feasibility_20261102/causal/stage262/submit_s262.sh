#!/bin/bash
# Stage 262 submission (rules in causal/stage262/NOTES.md, written 18 Dec 12:34 before any code or result): one CPU job,
# burden-s262 (16 cores, 64G; not h1-h3). Needs the user's OK.
#   bash out/burden_feasibility_20261102/causal/stage262/submit_s262.sh
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage262/submit_s262.sh      # checks only, prints what it would do
# Checks everything first, copies the job script, export262.py and score262.py into the checkout's stage262/
# (checksums checked), submits, and starts wait_s262.sh, which copies the aggregates back and reads the rules.
# Stage 260's submit_s260.sh (part x), adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage262
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
JOB=burden-s262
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
(cd "$S" && PYTHONPATH=.:../stage244:. OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore "$PY" -m unittest -q test_score262.py \
    > /dev/null 2>&1) || { echo "test_score262.py fails"; exit 1; }
echo "the tests pass on the PC"
ex=$(sha256sum "$S/export262.py" | cut -c1-12)
grep -q "^export262.py $ex; warm (stage228) 9a37181e57fe; export228 e39d2e2c8bc3$" "$S/check_export262.txt" \
    && grep -q "^CHECK EXPORT PASSES" "$S/check_export262.txt" \
    || { echo "check_export262.txt does not pass for this export262.py ($ex)"; exit 1; }
echo "the export check passes for this export262.py on stage 251's stand-in"
# PC path (under the study folder) : cluster path (the checkout has no causal/ level)
for pair in causal/stage228/warm.py:stage228/warm.py causal/stage228/export228.py:stage228/export228.py \
    code_audit.py:code_audit.py batch_price.py:batch_price.py causal/stage244/score244.py:stage244/score244.py \
    causal/stage107/adni_purepy.py:stage107/adni_purepy.py; do
    same "$D/${pair%%:*}" "$R/${pair#*:}"
done
echo "the cluster's code is the PC's"
shadow=$(remote "cd $R && ls stage262/warm.py stage262/export228.py stage262/code_audit.py stage262/batch_price.py \
    stage262/score244.py stage262/adni_purepy.py stage244/adni_purepy.py 2> /dev/null || true")
[ -z "$shadow" ] || { echo "a copy would be imported in place of the real one: $shadow"; exit 1; }
need="bank_n4_96/train_ids.npy bank_n4_64/manifest.csv stage105/anchors.csv"
for f in manifest.csv train_ids.npy train_t1.npy train_flair.npy train_t1_res.npy train_flair_res.npy; do
    need="$need stage246/extra/bank/$f"
done
for s in 42 1 2; do
    need="$need runs/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s/model.pt"
    need="$need runs/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s/report.json"
    need="$need stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s.npz"
    need="$need stage150/c512/exports/adni_n4_96_codebatch_predict1_c512_20k_j3_s$s.npz"
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
remote "test ! -e $R/adni/stage262 && test ! -e $R/adni/logs/stage262.log" \
    || { echo "stage 262 has already run (adni/stage262 or its log exists)"; exit 1; }
if grep -qE "$JOB( |$)" <<< "$jobs"; then echo "$JOB already exists"; exit 1; fi
echo "inputs are on the cluster; stage 262 has not run; checks passed"
run remote "mkdir -p $R/stage262 $R/adni/logs"
for f in job_s262.sh export262.py score262.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage262/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage262/$f"; fi
done
cmd="cd $REPO && bash $D/stage262/job_s262.sh > $D/adni/logs/stage262.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $HNODES \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s262.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted $JOB; wait_s262.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
