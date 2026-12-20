#!/bin/bash
# Stage 276 training submission (rules in causal/stage276/NOTES.md, written 20 Dec before any run). Only after the
# user's OK, and only once burden-s276-prep's gates pass and gate E's values are recorded (recorded.env). Checks
# everything first, copies the trainer copy, the export, the job scripts, recorded.env and the scorer into the checkout's
# stage276/ (checksums checked), submits nine V100 jobs (burden-s276-{a2,r1,a1}-s{42,1,2}; the four A100 nodes and
# h1-h3 excluded as in stages 251 and 267; 8 CPU cores each) and starts wait_s276.sh, which submits the scoring job and
# reads the rules.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage276/submit_s276.sh      # checks only, prints what it would do
# Stage 274's submit_s274.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage276
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
EXCLUDE="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d"
EXCLUDE="$EXCLUDE --exclude-node h1 --exclude-node h2 --exclude-node h3"
declare -A RUN=([A2]=adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo
    [R1]=adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly
    [A1]=adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo)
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
(cd $S && PYTHONPATH=.:../stage260:../stage222:../stage251:../..:../../../.. OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q test_score276 > /dev/null 2>&1) || { echo "stage 276's scorer tests fail"; exit 1; }
echo "the tests pass on the PC"
WARM=$(sha256sum $S/warm.py | cut -c1-12)
EXPORT=$(sha256sum $S/export276.py | cut -c1-12)
JOB=$(sha256sum $S/job_train.sh | cut -c1-12)
grep -q "^WARM_SHA=$WARM$" $S/job_train.sh && grep -q "^EXPORT_SHA=$EXPORT$" $S/job_train.sh \
    || { echo "job_train.sh does not name this warm.py ($WARM) and export276.py ($EXPORT)"; exit 1; }
grep -q "^copy $WARM export276 $EXPORT job_train.sh $JOB " $S/check_copy276.txt \
    && grep -q "^CHECK COPY 276 PASSES" $S/check_copy276.txt \
    || { echo "check_copy276.txt does not pass for these files"; exit 1; }
echo "check_copy276.txt passes for warm.py $WARM, export276.py $EXPORT, job_train.sh $JOB"
# Gate E's values: recorded from burden-s276-prep's report before this submission.
KEEP_SHA=TBD X2_DIGEST=TBD X1_DIGEST=TBD
# shellcheck source=/dev/null
source $S/recorded.env
for v in "$KEEP_SHA" "$X2_DIGEST" "$X1_DIGEST"; do
    [[ "$v" =~ ^[0-9a-f]{64}$ ]] || { echo "recorded.env is not filled in (gate E): run after burden-s276-prep"; exit 1; }
done
"$PY" - "$S" <<'EOF' || { echo "recorded.env does not match prep.json, or a prep gate fails"; exit 1; }
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
p = json.loads((out / "prep.json").read_text())
env = dict(line.split("=", 1) for line in (out / "recorded.env").read_text().split())
rec = json.loads((out / "recorded.json").read_text())
assert p["dups"]["gate_n"] and p["gate_o"]["gate_o"] and p["dups"]["equal_passes_step"] == 48000
assert env == {"KEEP_SHA": p["dups"]["keep_sha256"], "X2_DIGEST": p["digests"]["X2"]["sha256"],
               "X1_DIGEST": p["digests"]["X1"]["sha256"]}, env
assert rec == {"A2": [env["X2_DIGEST"], env["KEEP_SHA"]], "A1": [env["X1_DIGEST"], env["KEEP_SHA"]]}, rec
EOF
grep -q "$KEEP_SHA" $S/NOTES.md && grep -q "$X2_DIGEST" $S/NOTES.md && grep -q "$X1_DIGEST" $S/NOTES.md \
    || { echo "NOTES.md does not record gate E's values"; exit 1; }
[ "$(remote "sha256sum $R/adni/stage276/extra_keep.npy" | cut -c1-64)" = "$KEEP_SHA" ] \
    || { echo "the cluster's kept list is not the recorded one"; exit 1; }
echo "gate E's values are recorded and match prep.json and the cluster's kept list"
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "adni_width.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage260/seeds260.py" | cut -c1-12)" = 480c0515735c ] || { echo "stage260/seeds260.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage222/memorisation.py" | cut -c1-12)" = ae0cecd5ed06 ] || { echo "memorisation.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage222/seed_stability.py" | cut -c1-12)" = daf32adad324 ] || { echo "seed_stability.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage251/score251.py" | cut -c1-12)" = ed7f0c2d2c2e ] || { echo "stage251/score251.py changed"; exit 1; }
remote "test ! -e $R/stage90/warm.py" || { echo "stage90/warm.py exists: the export would import it, not the copy"; exit 1; }
same "$D/reference/flags.txt" "$R/reference/flags.txt"
same "$D/code_audit.py" "$R/code_audit.py"
for f in adni_anchors added_value code_to_code biomarker_graph leftover_tests more_labels adni_confounding name_content \
    own_parts shared_measures adni_audit nuisance diagnosis new_labels both_views swap_tests verify width recross edge \
    retrain; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
echo "adni_width.py, the measures, code_audit.py and stage187/ are the expected ones"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage276/extra192/bank_meta.json"
need="$need stage276/extra192/train_t1.npy stage276/extra192/train_flair.npy stage246/extra/bank/train_t1.npy"
for b in bank_n4_96 bank_n4_192; do
    for split in train val test; do need="$need $b/${split}_t1.npy $b/${split}_flair.npy"; done
done
for s in 42 1 2; do
    need="$need stage267/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s$s.npz"
    need="$need logs/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s$s.log logs/stage267_R_s$s.log"
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
for arm in A2 R1 A1; do
    for s in 42 1 2; do
        name=${RUN[$arm]}_s$s
        remote "test ! -e $R/adni/runs/$name && test ! -e $R/adni/logs/$name.log" || { echo "$name exists on the cluster"; exit 1; }
    done
done
remote "test ! -e $R/adni/stage276/exports && ! ls $R/adni/stage276/DONE_* > /dev/null 2>&1" \
    || { echo "adni/stage276 already holds exports or DONE files"; exit 1; }
echo "inputs are on the cluster; no stage 276 run exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s276-(a2|r1|a1|score)" <<< "$jobs"; then echo "a burden-s276 training or scoring job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage276 $R/adni/stage276/logs $R/adni/logs"
for f in warm.py export276.py job_train.sh recorded.env job_s276_score.sh score276.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage276/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage276/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "the trainer copy, the export, the job scripts, recorded.env and the scorer copied"
submit() { # NAME ARM SEED MEMORY_REQUEST MEMORY_LIMIT
    local cmd="cd $REPO && bash $D/stage276/job_train.sh $2 $3 >> $D/adni/logs/stage276_${2}_s$3.log 2>&1"
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request $4 --cpu-memory-limit $5 \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
}
# A1 reads 1 mm scans of 2,600+ people (about 75 GB): a larger memory limit lets the page cache hold more of them.
for arm in A2 R1 A1; do
    if [ "$arm" = A1 ]; then mem="96G 160G"; else mem="64G 128G"; fi
    for s in 42 1 2; do submit "burden-s276-${arm,,}-s$s" "$arm" "$s" $mem; done
done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s276.sh" </dev/null > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted the nine training jobs; wait_s276.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
