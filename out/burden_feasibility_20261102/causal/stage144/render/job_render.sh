#!/bin/bash
# The 2 mm autoencoder's images (stage 144; described, no rule): render96.py rebuilds the 2 mm bank's test subjects with
# stage 144's trained autoencoder and keeps three subjects' middle slices (the 10th, 50th and 90th percentile of the
# error). The user asked to see a 2 mm image (7 Dec); the slices leave the cluster only with the user's OK.
#   bash out/burden_feasibility_20261102/stage144/render/job_render.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage144/images
mkdir -p "$O"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "$(date '+%F %T') 2 mm autoencoder images on $(hostname)"
for f in "$A/stage144/ae96/models.pt" "$A/stage144/ae96/training.json" "$A/bank_n4_96/test_t1.npy" \
    "$A/bank_n4_96/test_flair.npy" "$D/stage144/train_ae.py"; do
    test -f "$f" || { echo "missing $f"; exit 1; }
done
python "$D/stage144/render/render96.py" "$A/bank_n4_96" "$A/stage144/ae96" "$O" --train-dir "$D/stage144"
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/summary.json"; then echo "summary.json holds a subject ID"; exit 1; fi
python -c "import numpy as np, sys
m = np.load('$O/images.npz')
want = {'scan', 'input', 'rebuilt', 'brain', 'range', 'error', 'r2'}
sys.exit('images.npz holds other arrays: ' + str(m.files)) if set(m.files) != want else None
open('$O/images_check.txt', 'w').write('ok: ' + ' '.join(sorted(m.files)) + '\n')
print('images checked')"
echo "$(date '+%F %T') DONE"
