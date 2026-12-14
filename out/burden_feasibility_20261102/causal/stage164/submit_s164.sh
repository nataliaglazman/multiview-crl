#!/bin/bash
# Stage 164's CPU-only job (rules in HANDOFF section 6, written 8 Dec about 18:40, amended at build before any ADNI
# result). Submit only with the user's OK. Nothing per subject is copied: the job reads what is already on the cluster.
# Read-only checks first: the pinned modules match stage 159's copies, the tests passed, the synthetic control S164
# passed, stage 159's job is done and its inputs are on the cluster, no adni/stage164 or stage164/ yet, a working runai
# login and no job of this name. Then it copies the code (checksums checked), submits burden-s164 and starts
# wait_s164.sh. DRY=1 makes the checks and only prints the copies and the submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s164
S=$D/causal/stage164
PINNED="region_adni.py slots.py crop_gate.py factor_map.py region_map.py read_map.py adni_anchors.py shared_measures.py
name_content.py more_labels.py added_value.py biomarker_graph.py adni_audit.py code_to_code.py own_parts.py
adni_confounding.py nuisance.py measure_names.json crops_anat.npz crops.json leftover_tests.py beyond_fs.py"
FILES="$PINNED nfl_check.py job_s164.sh"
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
    [ "$(sha256sum "$S/$f" | cut -c1-64)" = "$(sha256sum "$D/causal/stage159/$f" | cut -c1-64)" ] \
        || { echo "$f is not stage 159's copy"; exit 1; }
done
grep -q "^OK" "$S/test.txt" 2> /dev/null || { echo "the tests have not passed ($S/test.txt)"; exit 1; }
# option (b), 11 Dec: the control that counts is control_b.json (control.json, which failed, stays as the record)
grep -q '"passes": true' "$S/control_b.json" 2> /dev/null || { echo "the synthetic control S164 has not passed"; exit 1; }
echo "the pinned modules match stage 159's; the tests and the synthetic control passed"
remote "grep -q 'stage 159 DONE' $R/adni/logs/stage159.log" || { echo "stage 159's job has not finished"; exit 1; }
for f in adni/stage156/work/inputs.npz stage90/panel_check.py adni/stage144/ae96/trained.npz adni/stage105/anchors.csv \
    adni/stage138/freesurfer.csv adni/stage115/upenn_plasma.csv adni/stage115/mmse.csv adni/stage112b/demographics.csv \
    adni/stage112b/apoe.csv adni/bank_n4_96/manifest.csv adni/bank_n4_96/train_t1.npy adni/bank_n4_96/test_flair.npy; do
    remote "test -f $R/$f" || { echo "missing on the cluster: $f"; exit 1; }
done
for s in 42 1 2; do
    remote "test -s $R/adni/stage157/ae96_u20_s$s/training.json && test -f $R/adni/stage157/ae96_u20_s$s/trained.npz" \
        || { echo "stage 157's 2 mm autoencoder seed $s is missing"; exit 1; }
done
remote "test ! -e $R/adni/stage164 && test ! -e $R/stage164" || { echo "adni/stage164 or stage164/ already exists"; exit 1; }
echo "inputs are on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage164 $R/adni/stage164 $R/adni/logs"
for f in $FILES; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage164/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage164/$f"; fi
done
cmd="cd $REPO && bash $D/stage164/job_s164.sh > $D/adni/logs/stage164.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s164.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait_s164.sh is watching in the background (log $S/wait.log)"
fi
