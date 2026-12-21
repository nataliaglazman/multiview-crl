#!/bin/bash
# Stage 294 submission (rules in causal/stage294/NOTES.md, written 21 Dec before this code or any result). Needs the
# user's OK. Checks everything first (the tests, null check N complete and recorded in NOTES.md, every module's
# checksum on the cluster, the inputs, no stage 294 folder or job), copies the job script, the scorer and its core into
# the checkout's stage294/ (checksums checked), submits one CPU job (burden-s294; h1-h3 excluded as for stages 281, 287
# and 289) and starts wait_s294.sh, which copies back the aggregates and reads the rules.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage294/submit_s294.sh      # checks only, prints what it would do
# Stage 289's submit_s289.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage294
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
(cd $S && PYTHONPATH=.:../stage281:../stage260:../stage251:../stage187:../stage208:../..:../../../regional_pilot_20261028/shim:../../../..:../stage222 \
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q test_score294 > /dev/null 2>&1) || { echo "stage 294's tests fail"; exit 1; }
echo "the tests pass on the PC"
m=$("$PY" -c "import json, sys
d = json.load(open(sys.argv[1]))
assert d['draws'] == {'L': 10, 'C': 10} and 'readable' in d, d['draws']
print(f\"layout worlds {d['L']['right']} of 10, content worlds {d['C']['right']} of 10\")" "$S/sim.json") \
    || { echo "null check N is not complete (sim.json)"; exit 1; }
grep -q "^- \*\*Null check N result: $m" "$S/NOTES.md" || { echo "NOTES.md does not record: $m"; exit 1; }
echo "null check N complete: $m; recorded in NOTES.md"
SCORE=$(sha256sum $S/score294.py | cut -c1-12)
CORE=$(sha256sum $S/core294.py | cut -c1-12)
grep -q "^SCORE_SHA=$SCORE$" $S/job_s294.sh || { echo "job_s294.sh does not name this score294.py ($SCORE)"; exit 1; }
grep -q "^CORE_SHA=$CORE$" $S/job_s294.sh || { echo "job_s294.sh does not name this core294.py ($CORE)"; exit 1; }
bash -n $S/job_s294.sh || { echo "job_s294.sh does not parse"; exit 1; }
echo "job_s294.sh names score294.py $SCORE and core294.py $CORE"
same "$D/causal/stage222/seed_stability.py" "$R/stage222/seed_stability.py"
same "$D/causal/stage281/score281.py" "$R/stage281/score281.py"
same "$D/causal/stage281/core281.py" "$R/stage281/core281.py"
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
for f in score294.py core294.py score281.py core281.py seed_stability.py score260.py score251.py subfields208.py \
    residual.py adni_anchors.py own_parts.py shared_measures.py width.py swap_tests.py new_labels.py code_to_code.py; do
    remote "test ! -e $R/stage90/$f" || { echo "stage90/$f exists: the job would import it before its own copy"; exit 1; }
    case "$f" in residual.py) ;; *) remote "test ! -e $R/$f" || { echo "$f sits in the checkout's root"; exit 1; } ;; esac
done
echo "the cluster's reader, loaders and stage187/ are the expected ones"
need="stage272/score.json stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
need="$need stage112b/demographics.csv stage112b/apoe.csv stage115/upenn_plasma.csv stage115/mmse.csv"
need="$need stage146/tables stage173/tables stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
for s in 42 1 2; do
    need="$need stage175/ae96_u512_s$s/trained.npz"
done
need="$need stage272/exports_ckpt/${RRUN}42_step8k.npz stage272/exports_ckpt/${RRUN}1_step16k.npz"
need="$need stage272/exports_ckpt/${RRUN}2_step8k.npz"
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
remote "test ! -e $R/adni/stage294 && test ! -e $R/stage294" || { echo "adni/stage294 or stage294/ already exists"; exit 1; }
echo "R_stop's three exports, ae512's codes and stage 281's label tables are on the cluster; no stage 294 folder exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s294" <<< "$jobs"; then echo "a burden-s294 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage294 $R/adni/stage294 $R/adni/logs"
for f in job_s294.sh score294.py core294.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage294/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage294/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "the job script, the scorer and its core copied"
cmd="cd $REPO && bash $D/stage294/job_s294.sh > $D/adni/logs/stage294.log 2>&1"
run remote "runai training standard submit burden-s294 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    setsid nohup bash "$S/wait_s294.sh" > "$S/wait.log" 2>&1 < /dev/null &
    echo $! > "$S/wait.pid"
    echo "submitted burden-s294; wait_s294.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
