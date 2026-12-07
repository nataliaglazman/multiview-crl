#!/bin/bash
# Stage 130, step 1 (rules in HANDOFF section 6, written 4 Dec about 16:12, before any result): one CPU-only Run:ai job,
# burden-s130-bank2mm (32 cores, no GPU, no training). Run on the PC with the user's OK for Run:ai. Read-only checks
# first:
#   - runai can list jobs (the login is current) and no job of this name exists;
#   - neither the 2 mm bank nor stage 130's output exists yet;
#   - the cluster's adni_bank.py takes --spacing and --res, and residual_bank.py and residual.py are there (the
#     cluster has no panel_check.py, so the 64 PCA scores' kernel readout, described only, is left out there);
#   - stage 68's data folder, labels and SimpleITK install, the 3 mm bank (subjects, images, PCA basis, manifest) and
#     stage 105's anchors are there.
# Then it copies resolution_check.py, job.sh and the pinned adni_anchors.py into the cluster's stage130/ (checksums
# checked; an existing copy must already match), submits, and starts fetch.sh in the background. DRY=1 makes the checks
# and prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage130
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
JOB=burden-s130-bank2mm
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
! grep -q "$JOB" <<< "$jobs" || { echo "a job named $JOB already exists"; exit 1; }
remote "test ! -e $A/bank_n4_96 && test ! -e $A/bank_n4_96.log && test ! -e $A/stage130" \
    || { echo "the 2 mm bank or stage 130's output already exists on the cluster"; exit 1; }
remote "grep -q -- '--spacing' $R/adni_bank.py && grep -q -- '--res' $R/adni_bank.py" \
    || { echo "the cluster's adni_bank.py takes no --spacing or --res"; exit 1; }
needed="$R/residual_bank.py $R/residual.py $A/stage105/anchors.csv $A/bank_n4_64/manifest.csv"
needed+=" /nfs/home/nglazman/nmpevqvae/labels_cleaned_3class_demog.csv"
for split in train val test; do
    needed+=" $A/bank_n4_64/${split}_ids.npy $A/bank_n4_64/${split}_t1.npy $A/bank_n4_64/${split}_flair.npy"
done
needed+=" $A/bank_n4_64/basis_t1.npz $A/bank_n4_64/basis_flair.npz"
missing=$(remote "for f in $needed; do test -f \$f || echo \$f; done; test -d /nfs/home/nglazman/data/ADNI_stripped_masks \
    || echo ADNI_stripped_masks; test -d /nfs/home/nglazman/.pyuser/py312 || echo 'the SimpleITK install (.pyuser/py312)'")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
echo "inputs present; checks passed"
copy() {  # SOURCE DEST: copy unless DEST already matches; an existing different DEST stops the submission
    local here there
    here=$(sha256sum "$D/$1" | cut -c1-64)
    there=$(remote "sha256sum $R/$2 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "$2 already matches (${here:0:12})"; return; fi
    [ -z "$there" ] || { echo "$R/$2 exists and differs (${there:0:12} vs ${here:0:12})"; exit 1; }
    run remote "mkdir -p $(dirname "$R/$2")"
    run scp -q -o BatchMode=yes "$D/$1" "$HOST:$R/$2"
    if [ "${DRY:-0}" != 1 ]; then
        there=$(remote "sha256sum $R/$2" | cut -c1-64)
        [ "$there" = "$here" ] || { echo "checksum differs for $2"; exit 1; }
        echo "copied $2 (${here:0:12})"
    fi
}
for f in resolution_check.py job.sh adni_anchors.py; do
    copy "causal/stage130/$f" "stage130/$f"
done
run remote "mkdir -p $A/logs"
cmd="cd $REPO && bash $D/stage130/job.sh > $D/adni/logs/stage130.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/fetch.sh" > "$S/fetch.log" 2>&1 &
    echo "submitted $JOB; fetch.sh is waiting in the background (log $S/fetch.log)"
fi
