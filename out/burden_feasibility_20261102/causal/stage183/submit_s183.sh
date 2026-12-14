#!/bin/bash
# Stage 183's CPU-only job (rules in causal/stage183/NOTES.md, written 11 Dec, before any result). Submit only with the
# user's OK. Nothing per subject is copied: the job reads stage 131's runs and exports and stage 156's and 158's cached
# inputs where they are on the cluster.
# Read-only checks first: the pinned modules match stage 156's (shared_atrophy.py stage 158's), the tests passed, the
# simulation has finished and its margin is the code's, stages 156 and 158 are done and their inputs are on the
# cluster, the three runs, their exports and the bank are there, no adni/stage183 or stage183/ yet, a working runai
# login and no job of this name. Then it copies the code (checksums checked), submits burden-s183 and starts
# wait_s183.sh. DRY=1 makes the checks and only prints the copies and the submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s183
S=$D/causal/stage183
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
PINNED="region_adni.py slots.py crop_gate.py factor_map.py region_map.py read_map.py adni_anchors.py shared_measures.py
name_content.py more_labels.py added_value.py biomarker_graph.py adni_audit.py code_to_code.py own_parts.py
adni_confounding.py nuisance.py measure_names.json crops_anat.npz crops.json"
FILES="$PINNED shared_atrophy.py where_lost.py job_s183.sh"
RUNS="adni_n4_96_codebatch_predict1_c20_20k_j3_s42 adni_n4_96_codebatch_predict1_c20_20k_j3_s1
adni_n4_96_codebatch_predict1_c20_20k_j3_s2"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
    echo "$(basename "$2") matches (${here:0:12})"
}
for f in $PINNED; do
    [ "$(sha256sum "$S/$f" | cut -c1-64)" = "$(sha256sum "$D/causal/stage156/$f" | cut -c1-64)" ] \
        || { echo "$f is not stage 156's copy"; exit 1; }
done
[ "$(sha256sum "$S/shared_atrophy.py" | cut -c1-64)" = "$(sha256sum "$D/causal/stage158/shared_atrophy.py" | cut -c1-64)" ] \
    || { echo "shared_atrophy.py is not stage 158's copy"; exit 1; }
grep -q "^OK" "$S/test.txt" 2> /dev/null || { echo "the tests have not passed ($S/test.txt)"; exit 1; }
[ -f "$S/sim.json" ] || { echo "the simulation has not finished"; exit 1; }
(cd "$S" && "$PY" -c "import json, where_lost as W; m = json.load(open('sim.json'))['margin']
assert W.MARGIN == m, (W.MARGIN, m)") > /dev/null 2>&1 || { echo "where_lost.MARGIN is not the simulation's margin"; exit 1; }
echo "the pinned modules match stages 156 and 158; the tests passed; the simulation finished and its margin is the code's"
remote "grep -q 'stage 156 DONE' $R/adni/logs/stage156.log" || { echo "stage 156's job has not finished"; exit 1; }
remote "grep -q 'stage 158 DONE' $R/adni/logs/stage158.log" || { echo "stage 158's job has not finished"; exit 1; }
for f in stage156/work/inputs.npz stage156/work/facts.json stage158/work/own_k1.npy stage158/work/ANAT.json \
    bank_n4_96/manifest.csv bank_n4_96/train_t1_res.npy bank_n4_96/test_flair_res.npy stage105/anchors.csv \
    stage138/freesurfer.csv; do
    remote "test -f $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }
done
for r in $RUNS; do
    for f in "runs/$r/model.pt" "runs/$r/report.json" "stage131/exports/$r.npz" \
        "stage150/c64/exports/${r/_c20_/_c64_}.npz"; do
        remote "test -f $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }
    done
done
for f in warm.py code_audit.py batch_price.py; do
    remote "test -f $R/$f" || { echo "missing on the cluster: $f"; exit 1; }
    echo "the cluster's $f: $(remote "sha256sum $R/$f" | cut -c1-12) (the PC's $(sha256sum "$D/$f" | cut -c1-12))"
done
remote "test ! -e $R/adni/stage183 && test ! -e $R/stage183" || { echo "adni/stage183 or stage183/ already exists"; exit 1; }
echo "inputs are on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage183 $R/adni/stage183 $R/adni/logs"
for f in $FILES; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage183/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage183/$f"; fi
done
cmd="cd $REPO && bash $D/stage183/job_s183.sh > $D/adni/logs/stage183.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s183.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait_s183.sh is watching in the background (log $S/wait.log)"
fi
