#!/bin/bash
# Stage 165's CPU-only job (rules in HANDOFF section 6, written 8 Dec 18:40, revision 1 at 18:46, before any ADNI result). Submit only with the
# user's OK. Nothing per subject is copied: the job reads stage 156's cached inputs where they are on the cluster.
# Read-only checks first: the pinned modules match stage 156's, the tests and the smoke run passed, the synthetic check S165r passed,
# stage 156's job is done and its inputs are on the cluster, no adni/stage165 or stage165/ yet, a working runai login
# and no job of this name. Then it copies the code (checksums checked), submits burden-s165 and starts wait_s165.sh.
# DRY=1 makes the checks and only prints the copies and the submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s165
S=$D/causal/stage165
PINNED="region_adni.py slots.py crop_gate.py factor_map.py region_map.py read_map.py adni_anchors.py shared_measures.py
name_content.py more_labels.py added_value.py biomarker_graph.py adni_audit.py code_to_code.py own_parts.py
adni_confounding.py nuisance.py measure_names.json crops_anat.npz crops.json"
FILES="$PINNED crop_readout.py seg_labels.json job_s165.sh"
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
grep -q "^rule S165r: passes" "$S/rules_synthetic.txt" 2> /dev/null || { echo "the synthetic check S165r has not passed"; exit 1; }
grep -q "^SMOKE OK" "$S/smoke.log" 2> /dev/null || { echo "the smoke run has not passed ($S/smoke.log)"; exit 1; }
[ "$(sha256sum "$D/adni_bank.py" | cut -c1-64)" = "$(remote "sha256sum $R/adni_bank.py" | cut -c1-64)" ] \
    || { echo "the cluster's adni_bank.py is not the PC's"; exit 1; }
echo "the pinned modules match stage 156's; the tests, the smoke run and S165r passed; adni_bank.py matches"
remote "grep -q 'stage 156 DONE' $R/adni/logs/stage156.log" || { echo "stage 156's job has not finished"; exit 1; }
for f in work/inputs.npz work/parcels.npz score.json; do
    remote "test -f $R/adni/stage156/$f" || { echo "missing on the cluster: adni/stage156/$f"; exit 1; }
done
for sp in train val test; do for k in t1 flair ids; do
    remote "test -f $R/adni/bank_n4_96/${sp}_$k.npy" || { echo "missing on the cluster: bank_n4_96/${sp}_$k.npy"; exit 1; }
done; done
for f in warm.py code_audit.py residual.py stage90/panel_check.py; do
    remote "test -f $R/$f" || { echo "missing on the cluster: $f"; exit 1; }
done
remote "test ! -e $R/adni/stage165 && test ! -e $R/stage165" || { echo "adni/stage165 or stage165/ already exists"; exit 1; }
echo "inputs are on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
# the segmentations: the user's own data, from the PC to the user's cluster folder, where they stay (the user's OK, 8 Dec)
SEGS_PC=/data/natalia/ADNI_synthseg_segs_mni
SEGS_CL=/nfs/home/nglazman/data/ADNI_synthseg_segs_mni
echo "$(date +%H:%M) copying the segmentations"
run rsync -a -e "ssh -o BatchMode=yes" "$SEGS_PC/" "$HOST:$SEGS_CL/"
if [ "${DRY:-0}" != 1 ]; then
    here=$(find "$SEGS_PC" -name '*_seg.nii.gz' | wc -l); there=$(remote "find $SEGS_CL -name '*_seg.nii.gz' | wc -l")
    hb=$(find "$SEGS_PC" -type f -printf '%s\n' | awk '{s += $1} END {printf "%.0f\n", s}')
    tb=$(remote "find $SEGS_CL -type f -printf '%s\n' | awk '{s += \$1} END {printf \"%.0f\n\", s}'")
    [ "$here" = "$there" ] && [ "$hb" = "$tb" ] || { echo "the copy differs: $here vs $there files, $hb vs $tb bytes"; exit 1; }
    echo "$(date +%H:%M) segmentations copied: $there files, $tb bytes, the same as the PC's"
fi
run remote "mkdir -p $R/stage165 $R/adni/stage165 $R/adni/logs"
for f in $FILES; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage165/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage165/$f"; fi
done
cmd="cd $REPO && bash $D/stage165/job_s165.sh > $D/adni/logs/stage165.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s165.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait_s165.sh is watching in the background (log $S/wait.log)"
fi
