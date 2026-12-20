#!/bin/bash
# Stage 275: copies to CREATE (synthetic data only) what its jobs need and CREATE lacks: the main bank's training files
# (the residual files are not needed: --no-residual never opens them), stage 145's crop_warm.py, this stage's trainer,
# stage 151's parcels (as stage 171's geo_parcels151.npz) and the job script; then compares sha256 on both sides for
# those files and the bank's other files. Nothing is submitted.
#   bash causal/stage275/create/copy.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."   # out/burden_feasibility_20261102
CM=/run/user/$(id -u)/cm-create
T=/scratch/users/k24058220/crl-2/multiview-crl/out/burden_feasibility_20261102
dst() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ControlPath="$CM" create "$1" 2> /dev/null; }
B=bank_causal_nofield_fixedpos
mkdir -p /tmp/stage275_copy && rm -rf /tmp/stage275_copy/* && mkdir -p /tmp/stage275_copy/stage145 /tmp/stage275_copy/stage275
cp causal/stage145/crop_warm.py /tmp/stage275_copy/stage145/
cp causal/stage275/parcel_warm.py causal/stage275/create/job.sbatch /tmp/stage275_copy/stage275/
cp causal/stage151/parcels.npz /tmp/stage275_copy/stage275/geo_parcels151.npz
echo "$(date '+%F %T') code"
tar cf - -C /tmp/stage275_copy stage145 stage275 | dst "mkdir -p $T && tar xf - -C $T" || { echo "FAILED: code"; exit 1; }
echo "$(date '+%F %T') bank training files"
tar cf - $B/train_t1_04.npy $B/train_flair.npy $B/train_cells.npy $B/train_vox.npy $B/train_zc.npy \
    | dst "tar xf - -C $T" || { echo "FAILED: bank"; exit 1; }
LIST="$B/train_t1_04.npy $B/train_flair.npy $B/train_cells.npy $B/train_vox.npy $B/train_zc.npy $B/test_t1_04.npy"
LIST="$LIST $B/test_flair.npy $B/test_vox.npy $B/test_zc.npy $B/test_cells.npy"
here=$( (sha256sum $LIST; cd /tmp/stage275_copy && sha256sum stage145/crop_warm.py stage275/*) )
there=$(dst "cd $T && sha256sum $LIST stage145/crop_warm.py stage275/geo_parcels151.npz stage275/job.sbatch stage275/parcel_warm.py")
if [ -n "$there" ] && [ "$(sort -k2 <<< "$here")" = "$(sort -k2 <<< "$there")" ]; then
    echo "$(date '+%F %T') IDENTICAL: $(wc -l <<< "$there") files have the same sha256 on both sides"
else
    echo "$(date '+%F %T') DIFFERENT:"; diff <(sort -k2 <<< "$here") <(sort -k2 <<< "$there") | head; exit 1
fi
