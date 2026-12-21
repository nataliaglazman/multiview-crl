#!/bin/bash
# Stage 281 submission (rules in causal/stage281/NOTES.md, written 20 Dec before this code or any result). Only after the
# user's OK. Checks everything first (the tests, noise check N's n95 written in NOTES.md, every module's checksum on the
# cluster, the inputs, no stage 281 folder or job), copies the job script, the scorer and the reader into the
# checkout's stage281/ (checksums checked), submits one CPU job (burden-s281; h1-h3 excluded as for stage 272) and
# starts wait_s281.sh, which copies back the aggregates and reads the rules.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage281/submit_s281.sh      # checks only, prints what it would do
# Stage 272's submit_s272.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage281
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
RRUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
(cd $S && PYTHONPATH=.:../stage260:../stage251:../stage187:../stage208:../..:../../../regional_pilot_20261028/shim:../../../.. \
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q test_score281 > /dev/null 2>&1) || { echo "stage 281's tests fail"; exit 1; }
echo "the tests pass on the PC"
n95=$("$PY" -c "import json, sys
d = json.load(open(sys.argv[1]))
assert len(d['false_counts']) == 6 and d['settings']['MARGIN'] == 0.05, d
print(d['n95'])" "$S/sim.json") || { echo "noise check N is not complete (sim.json)"; exit 1; }
grep -q "^- \*\*Noise check N result.*n95 = $n95\b" "$S/NOTES.md" || { echo "NOTES.md does not record n95 = $n95"; exit 1; }
echo "noise check N complete: n95 = $n95, recorded in NOTES.md"
SCORE=$(sha256sum $S/score281.py | cut -c1-12)
CORE=$(sha256sum $S/core281.py | cut -c1-12)
grep -q "^SCORE_SHA=$SCORE$" $S/job_s281.sh || { echo "job_s281.sh does not name this score281.py ($SCORE)"; exit 1; }
grep -q "^CORE_SHA=$CORE$" $S/job_s281.sh || { echo "job_s281.sh does not name this core281.py ($CORE)"; exit 1; }
bash -n $S/job_s281.sh || { echo "job_s281.sh does not parse"; exit 1; }
echo "job_s281.sh names score281.py $SCORE and core281.py $CORE"
same "$D/causal/stage260/score260.py" "$R/stage260/score260.py"
same "$D/causal/stage251/score251.py" "$R/stage251/score251.py"
same "$D/causal/stage208/subfields208.py" "$R/stage208/subfields208.py"
same "$D/panel_check.py" "$R/stage90/panel_check.py"
same "$D/pool_check.py" "$R/stage90/pool_check.py"
same "$D/residual.py" "$R/residual.py"
for f in adni_anchors added_value code_to_code biomarker_graph more_labels adni_confounding own_parts shared_measures \
    adni_audit new_labels swap_tests width recross leftover_tests name_content both_views verify; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
for f in score260.py score251.py subfields208.py panel_check.py pool_check.py residual.py adni_anchors.py recross.py \
    width.py own_parts.py; do
    [ "$f" = panel_check.py ] || [ "$f" = pool_check.py ] || remote "test ! -e $R/stage90/$f" \
        || { echo "stage90/$f exists: the job would import it before its own copy"; exit 1; }
done
echo "the cluster's reader, label builders and stage187/ are the expected ones"
need="bank_n4_96/train_t1.npy bank_n4_96/train_flair.npy bank_n4_96/val_t1.npy bank_n4_96/val_flair.npy"
need="$need bank_n4_96/test_t1.npy bank_n4_96/test_flair.npy bank_n4_96/basis_t1.npz bank_n4_96/basis_flair.npz"
need="$need bank_n4_96/train_ids.npy bank_n4_96/val_ids.npy bank_n4_96/test_ids.npy"
need="$need stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage112b/demographics.csv"
need="$need stage112b/apoe.csv stage115/upenn_plasma.csv stage115/mmse.csv stage146/tables stage173/tables"
need="$need stage208/tables/ADNI_PICSLASHS_14Dec2026.csv stage272/score.json"
for s in 42 1 2; do
    need="$need stage175/ae96_u512_s$s/trained.npz stage175/ae96_u512_s$s/untrained.npz"
done
need="$need stage272/exports_ckpt/${RRUN}42_step8k.npz stage272/exports_ckpt/${RRUN}1_step16k.npz"
need="$need stage272/exports_ckpt/${RRUN}2_step8k.npz"
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
remote "test ! -e $R/adni/stage281 && test ! -e $R/stage281" || { echo "adni/stage281 or stage281/ already exists"; exit 1; }
echo "R_stop's three exports, ae512's codes and twins, the tables and the other inputs are on the cluster; no stage 281 folder exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s281" <<< "$jobs"; then echo "a burden-s281 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage281 $R/adni/stage281 $R/adni/logs"
for f in job_s281.sh score281.py core281.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage281/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage281/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "the job script, the scorer and the reader copied"
cmd="cd $REPO && bash $D/stage281/job_s281.sh > $D/adni/logs/stage281.log 2>&1"
run remote "runai training standard submit burden-s281 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    setsid nohup bash "$S/wait_s281.sh" > "$S/wait.log" 2>&1 < /dev/null &
    echo $! > "$S/wait.pid"
    echo "submitted burden-s281; wait_s281.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
