#!/bin/bash
# The stage 115b follow-up's 14-unit autoencoders rendered on three held-out ADNI subjects, inside one CPU-only Run:ai
# job (described only; the user asked to see the images on 4 Dec and allowed these per-subject slices, with no IDs,
# back to the PC). render.py reuses the follow-up's train.py read-only. A few minutes.
#   bash out/burden_feasibility_20261102/stage115b_autoencoder_images/job.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage115b_autoencoder_images
mkdir -p "$O"
rm -f "$O/DONE"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "$(date '+%F %T') ae14 images on $(hostname)"
for f in "$A/stage115b_autoencoder/models.pt" "$A/stage115b_autoencoder/training.json" "$A/bank_n4_64/test_t1.npy" \
    "$A/bank_n4_64/test_flair.npy" "$D/stage115b_autoencoder/train.py"; do
    test -f "$f" || { echo "missing $f"; exit 1; }
done
python -c "import numpy, torch; print('numpy', numpy.__version__, '| torch', torch.__version__)"
python "$D/stage115b_autoencoder_images/render.py" "$A/bank_n4_64" "$A/stage115b_autoencoder" "$O" \
    --train-dir "$D/stage115b_autoencoder"
if grep -qE '[0-9]{3}_S_[0-9]{4}' "$O/summary.json"; then echo "summary.json holds a subject ID"; exit 1; fi
echo DONE > "$O/DONE"
echo "$(date '+%F %T') DONE"
