#!/bin/bash
# Stage 159's CPU-only job (rules in HANDOFF section 6, written 8 Dec about 14:30, amended about 14:45, before any
# result). Submit only with the user's OK. Nothing per subject is copied: the job reads what is already on the cluster.
# Read-only checks first: the pinned modules match stages 156's and 147's, the tests passed, the synthetic control
# passed, stage 156's inputs and floors are on the cluster, stage 157's three 2 mm autoencoders have trained, no
# adni/stage159 or stage159/ yet, a working runai login and no job of this name. Then it copies the code (checksums
# checked), submits burden-s159 and starts wait_s159.sh. DRY=1 makes the checks and only prints the copies and the
# submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s159
S=$D/causal/stage159
PINNED="region_adni.py slots.py crop_gate.py factor_map.py region_map.py read_map.py adni_anchors.py shared_measures.py
name_content.py more_labels.py added_value.py biomarker_graph.py adni_audit.py code_to_code.py own_parts.py
adni_confounding.py nuisance.py measure_names.json crops_anat.npz crops.json"
FILES="$PINNED leftover_tests.py beyond_fs.py job_s159.sh"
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
[ "$(sha256sum "$S/leftover_tests.py" | cut -c1-64)" = "$(sha256sum "$D/causal/stage147/leftover_tests.py" | cut -c1-64)" ] \
    || { echo "leftover_tests.py is not stage 147's copy"; exit 1; }
grep -q "^OK" "$S/test.txt" 2> /dev/null || { echo "the tests have not passed ($S/test.txt)"; exit 1; }
grep -q '"passes": true' "$S/control.json" 2> /dev/null || { echo "the synthetic control has not passed"; exit 1; }
echo "the pinned modules match stages 156's and 147's; the tests and the synthetic control passed"
for f in inputs.npz facts.json; do
    remote "test -f $R/adni/stage156/work/$f" || { echo "missing on the cluster: adni/stage156/work/$f"; exit 1; }
done
for s in 42 1 2; do
    remote "test -f $R/adni/stage156/floors/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz" \
        || echo "note: stage 156's floor for seed $s is missing (FLOOR falls back as the rules say)"
    remote "test -s $R/adni/stage157/ae96_u20_s$s/training.json && test -f $R/adni/stage157/ae96_u20_s$s/trained.npz" \
        || { echo "stage 157's 2 mm autoencoder seed $s has not finished"; exit 1; }
done
for f in stage90/panel_check.py residual.py adni/stage144/ae96/trained.npz adni/stage105/anchors.csv \
    adni/stage138/freesurfer.csv adni/stage115/upenn_plasma.csv; do
    remote "test -f $R/$f" || { echo "missing on the cluster: $f"; exit 1; }
done
remote "test ! -e $R/adni/stage159 && test ! -e $R/stage159" || { echo "adni/stage159 or stage159/ already exists"; exit 1; }
echo "inputs are on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage159 $R/adni/stage159 $R/adni/logs"
for f in $FILES; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage159/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage159/$f"; fi
done
cmd="cd $REPO && bash $D/stage159/job_s159.sh > $D/adni/logs/stage159.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s159.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait_s159.sh is watching in the background (log $S/wait.log)"
fi
