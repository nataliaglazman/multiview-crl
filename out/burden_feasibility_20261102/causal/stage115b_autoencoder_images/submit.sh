#!/bin/bash
# Renders the stage 115b follow-up's 14-unit autoencoders on three held-out ADNI subjects as one CPU-only Run:ai job,
# burden-ae14-images (described only; the user asked to see the images on 4 Dec, option 2, and allowed these
# per-subject slices, with no IDs, back to the PC). Read-only checks first:
#   - runai can list jobs (the login is current) and no job of this name exists;
#   - the follow-up's models.pt and training.json and the bank's test split are on the cluster;
#   - the cluster's train.py, which render.py imports read-only, is the PC's.
# Then it copies render.py and job.sh into the cluster's stage115b_autoencoder_images/ (checksums checked; an existing
# copy must already match), submits, and starts fetch.sh in the background. fetch.sh copies images.npz and
# summary.json back when the job is done and draws the figures. DRY=1 makes the checks and prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage115b_autoencoder_images
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-ae14-images
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
! grep -q "$JOB" <<< "$jobs" || { echo "a job named $JOB already exists"; exit 1; }
remote "test -f $R/adni/stage115b_autoencoder/models.pt && test -f $R/adni/stage115b_autoencoder/training.json \
    && test -f $R/adni/bank_n4_64/test_t1.npy && test -f $R/adni/bank_n4_64/test_flair.npy" \
    || { echo "the follow-up's models or the bank's test split are missing on the cluster"; exit 1; }
here=$(sha256sum "$D/causal/stage115b_autoencoder/train.py" | cut -c1-64)
there=$(remote "sha256sum $R/stage115b_autoencoder/train.py" | cut -c1-64)
[ "$here" = "$there" ] || { echo "the cluster's train.py differs from the PC's (${there:0:12} vs ${here:0:12})"; exit 1; }
echo "train.py ${here:0:12} on both machines; checks passed"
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
copy causal/stage115b_autoencoder_images/render.py stage115b_autoencoder_images/render.py
copy causal/stage115b_autoencoder_images/job.sh stage115b_autoencoder_images/job.sh
run remote "mkdir -p $R/adni/logs"
cmd="cd $REPO && bash $D/stage115b_autoencoder_images/job.sh > $D/adni/logs/ae14_images.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 4 --cpu-core-limit 8 --cpu-memory-request 16G --cpu-memory-limit 32G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/fetch.sh" > "$S/fetch.log" 2>&1 &
    echo "submitted $JOB; fetch.sh is waiting in the background (log $S/fetch.log)"
fi
