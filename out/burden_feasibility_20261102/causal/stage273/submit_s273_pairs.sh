#!/bin/bash
# Stage 273, check P submission (post hoc; definitions in causal/stage273/NOTES.md "Check P", written 20 Dec 10:44): one
# CPU job, burden-s273-pairs (8 cores, 32G; not h1-h3). The user's "Run the check" (20 Dec) covers it.
#   bash out/burden_feasibility_20261102/causal/stage273/submit_s273_pairs.sh
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage273/submit_s273_pairs.sh    # checks only, prints what it would do
# Stage 262's submit_s262_b.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage273
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
JOB=burden-s273-pairs
HNODES="--exclude-node h1 --exclude-node h2 --exclude-node h3"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login|unauthorized|expired' <<< "$jobs"; then
    echo "runai is not logged in"; exit 1
fi
(cd "$S" && PYTHONPATH=.:../stage260:../stage222:../stage262:../stage244:. OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q test_pairs273.py > /dev/null 2>&1) || { echo "a check P test fails"; exit 1; }
echo "the tests pass on the PC"
for pair in stage273/score273.py stage260/seeds260.py stage222/memorisation.py stage222/seed_stability.py \
    stage262/bank262.py stage262/dupcheck262.py stage262/score262.py stage244/score244.py stage107/adni_purepy.py; do
    same "$D/causal/$pair" "$R/$pair"
done
echo "the cluster's code is the PC's (score273.py the one stage 273's scoring ran; bank262.py the one check B ran)"
shadow=$(remote "cd $R && for m in seeds260 memorisation seed_stability bank262 dupcheck262 score262 score244 adni_purepy; do \
    for d in stage273 stage260; do test -e \$d/\$m.py && [ \$d/\$m.py != stage260/seeds260.py ] && echo \$d/\$m.py; done; done; true")
[ -z "$shadow" ] || { echo "a copy would be imported in place of the real one: $shadow"; exit 1; }
need="stage262/codes/E512_s42.npz stage262/codes/E512_s1.npz stage262/codes/E512_s2.npz bank_n4_64/manifest.csv"
need="$need stage105/anchors.csv stage273/score.json stage262/bank.json"
for s in 42 1 2; do
    need="$need stage273/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_cmapenc_scanonly_s$s.npz"
    need="$need stage267/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s$s.npz"
    need="$need stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s.npz"
    need="$need stage175/ae96_u512_s$s/trained.npz"
    need="$need stage273/exports_10k/adni_n4_96_codebatch_predict0_c512_20k_j3_cmapenc_scanonly_s${s}_step10k.npz"
    need="$need stage267/exports_10k/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s${s}_step10k.npz"
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
same "$S/score.json" "$R/adni/stage273/score.json"
same "$D/causal/stage262/bank.json" "$R/adni/stage262/bank.json"
echo "inputs are on the cluster; the PC's score.json and bank.json are the cluster's"
remote "test ! -e $R/adni/stage273/pairs.json && test ! -e $R/adni/logs/stage273_pairs.log" \
    || { echo "check P has already run (adni/stage273/pairs.json or its log exists)"; exit 1; }
if grep -qE "$JOB( |$)" <<< "$jobs"; then echo "$JOB already exists"; exit 1; fi
echo "check P has not run; checks passed"
for f in job_s273_pairs.sh pairs273.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage273/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage273/$f"; fi
done
cmd="cd $REPO && bash $D/stage273/job_s273_pairs.sh > $D/adni/logs/stage273_pairs.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $HNODES \
    --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 32G --cpu-memory-limit 64G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s273_pairs.sh" > "$S/wait_pairs.log" 2>&1 &
    echo $! > "$S/wait_pairs.pid"
    echo "submitted $JOB; wait_s273_pairs.sh (PID $(cat "$S/wait_pairs.pid")) is watching (log $S/wait_pairs.log)"
fi
