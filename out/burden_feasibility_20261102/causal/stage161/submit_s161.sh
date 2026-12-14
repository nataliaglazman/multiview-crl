#!/bin/bash
# Stage 161's CPU-only job (rules in HANDOFF section 6, written 8 Dec 15:07, amended 15:23, before any result). Submit only with the
# user's OK. Nothing per subject is copied: the job reads stage 156's cached inputs where they are on the cluster.
# Read-only checks first: the pinned modules match stage 156's, the tests passed, the synthetic reference has finished,
# stage 156's job is done and its inputs are on the cluster, no adni/stage161 or stage161/ yet, a working runai login
# and no job of this name. Then it copies the code (checksums checked), submits burden-s161 and starts wait_s161.sh.
# DRY=1 makes the checks and only prints the copies and the submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s161
S=$D/causal/stage161
PINNED="region_adni.py slots.py crop_gate.py factor_map.py region_map.py read_map.py adni_anchors.py shared_measures.py
name_content.py more_labels.py added_value.py biomarker_graph.py adni_audit.py code_to_code.py own_parts.py
adni_confounding.py nuisance.py measure_names.json crops_anat.npz crops.json"
FILES="$PINNED pair_share.py job_s161.sh"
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
grep -q "^OK" "$S/test.txt" 2> /dev/null || { echo "the tests have not passed ($S/test.txt)"; exit 1; }
[ -f "$S/synthetic/s161.json" ] || { echo "the synthetic reference has not finished"; exit 1; }
echo "the pinned modules match stage 156's; the tests passed; the synthetic reference finished"
remote "grep -q 'stage 156 DONE' $R/adni/logs/stage156.log" || { echo "stage 156's job has not finished"; exit 1; }
for f in inputs.npz facts.json ANAT.json GEO8.json GEO16.json; do
    remote "test -f $R/adni/stage156/work/$f" || { echo "missing on the cluster: adni/stage156/work/$f"; exit 1; }
done
for f in warm.py code_audit.py residual.py stage90/panel_check.py; do
    remote "test -f $R/$f" || { echo "missing on the cluster: $f"; exit 1; }
done
remote "test ! -e $R/adni/stage161 && test ! -e $R/stage161" || { echo "adni/stage161 or stage161/ already exists"; exit 1; }
echo "inputs are on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage161 $R/adni/stage161 $R/adni/logs"
for f in $FILES; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage161/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage161/$f"; fi
done
cmd="cd $REPO && bash $D/stage161/job_s161.sh > $D/adni/logs/stage161.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s161.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait_s161.sh is watching in the background (log $S/wait.log)"
fi
