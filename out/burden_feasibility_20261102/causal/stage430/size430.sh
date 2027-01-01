#!/bin/bash
# This stage's training on made-up scans of the real size (96 voxels) with the real boxes: 6 steps a setting, processor only; time a step and memory.   bash size430.sh WORK
S=$(cd "$(dirname "$0")" && pwd); cd "$S/../../../.." || exit 1; W=$1; mkdir -p "$W/bank_n4_96" || exit 1; PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore PYTHONPATH=$S:$S/../stage415:$S/../stage333:$S/../stage305:$S/../stage90:$S/../..:out/regional_pilot_20261028/shim:.
"$PY" - "$W/bank_n4_96" <<'EOT'
import sys
import numpy as np
b, rng, n0 = sys.argv[1], np.random.default_rng(4), 0
open(b + "/bank_meta.json", "w").write("{}")
for split, n in (("train", 64), ("val", 34)):
    shared = rng.standard_normal((n, 12, 12, 12), dtype=np.float32).repeat(8, 1).repeat(8, 2).repeat(8, 3)
    for view, sign in (("t1", 1), ("flair", -1)):
        np.save(f"{b}/{split}_{view}.npy", (sign * shared + .4 * rng.standard_normal(shared.shape, dtype=np.float32)).astype(np.float16))
    np.save(f"{b}/{split}_ids.npy", np.array([f"made{n0 + i:04d}" for i in range(n)])); n0 += n
EOT
for k in 256 1024 avg cell; do
    S430_BOXES=$S/boxes430.npz /usr/bin/time -f "%M kB, %e s" "$PY" "$S/whole430.py" train $k "$W/bank_n4_96" "$W/a_small${k}w4_j1p5_s42" cold 6 6 --pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 \
        --content-units 512 --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 > "$W/log_$k" 2>&1; echo "$k: exit $?"
    grep -a "small\|DONE\|Error\|kB" "$W/log_$k" | cut -c1-260
done
