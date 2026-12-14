#!/bin/bash
# Stage 157, step 1 (rules in HANDOFF section 6, written 8 Dec about 09:35, before any result): one CPU-only Run:ai job,
# burden-s157-bank1mm (32 cores, no GPU, no training). Run on the PC with the user's OK for Run:ai. Stage 130's
# submit.sh, one step finer. Read-only checks first:
#   - runai can list jobs (the login is current) and no job of this name exists;
#   - neither the 1 mm bank nor stage 157's output exists yet;
#   - the cluster's NFS has at least 150 GB free (the bank and its residuals are about 90 GB);
#   - the cluster's adni_bank.py takes --spacing and --res, and residual_bank.py and residual.py are there;
#   - stage 68's data folder, labels and SimpleITK install, the 2 mm bank (subjects, images, PCA basis), the 3 mm
#     bank's manifest (stage 130's) and stage 105's anchors are there.
# Then it copies resolution_check.py, job_s157a.sh and the pinned adni_anchors.py into the cluster's stage157/
# (checksums checked; an existing copy must already match), submits, and starts wait_s157a.sh in the background.
# DRY=1 makes the checks and prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage157
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
JOB=burden-s157-bank1mm
FREE_GB=150
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
! grep -q "$JOB" <<< "$jobs" || { echo "a job named $JOB already exists"; exit 1; }
remote "test ! -e $A/bank_n4_192 && test ! -e $A/bank_n4_192.log && test ! -e $A/stage157" \
    || { echo "the 1 mm bank or stage 157's output already exists on the cluster"; exit 1; }
free=$(remote "df -BG --output=avail $A | tail -1" | tr -dc '0-9')
[ "${free:-0}" -ge $FREE_GB ] || { echo "only ${free:-?} GB free on the cluster's NFS (needs $FREE_GB)"; exit 1; }
echo "NFS: $free GB free"
remote "grep -q -- '--spacing' $R/adni_bank.py && grep -q -- '--res' $R/adni_bank.py" \
    || { echo "the cluster's adni_bank.py takes no --spacing or --res"; exit 1; }
needed="$R/residual_bank.py $R/residual.py $A/stage105/anchors.csv $A/bank_n4_64/manifest.csv"
needed+=" /nfs/home/nglazman/nmpevqvae/labels_cleaned_3class_demog.csv"
for split in train val test; do
    needed+=" $A/bank_n4_96/${split}_ids.npy $A/bank_n4_96/${split}_t1.npy $A/bank_n4_96/${split}_flair.npy"
done
needed+=" $A/bank_n4_96/basis_t1.npz $A/bank_n4_96/basis_flair.npz"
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
for f in resolution_check.py job_s157a.sh adni_anchors.py; do
    copy "causal/stage157/$f" "stage157/$f"
done
run remote "mkdir -p $A/logs"
cmd="cd $REPO && bash $D/stage157/job_s157a.sh > $D/adni/logs/stage157a.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s157a.sh" > "$S/wait_s157a.log" 2>&1 &
    echo "submitted $JOB; wait_s157a.sh is waiting in the background (log $S/wait_s157a.log)"
fi
