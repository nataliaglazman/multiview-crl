#!/bin/bash
# run26.py on made-up scans of 128 made-up people (noise in a ball), 60 steps; no simulated brain is touched
. "$(dirname "$0")/env26.sh"; W=/data/natalia/stage418_trial/m26; mkdir -p $W/bank $W/runs; export M26_PATTERNS=40
$PY - $W/bank <<'P'
import sys, numpy as np
rng = np.random.default_rng(0); g = np.indices((64,) * 3) - 31.5; ball = (g ** 2).sum(0) < 24 ** 2
from scipy.ndimage import gaussian_filter
for s, n in (("train", 128), ("val", 48), ("test", 48)):
    z = rng.normal(size=(n, 9)).astype(np.float32); base = np.stack([gaussian_filter(rng.normal(size=(64,) * 3), 2) for _ in range(n)]) * 5
    for v in ("t1_04", "flair"): np.save(f"{sys.argv[1]}/{s}_{v}.npy", ((base + 1 + .3 * rng.normal(size=base.shape)) * ball).astype(np.float16))
    np.save(f"{sys.argv[1]}/{s}_zc.npy", z); np.save(f"{sys.argv[1]}/{s}_vox.npy", np.abs(z[:, 2])); np.save(f"{sys.argv[1]}/{s}_cells.npy", np.abs(rng.normal(size=(n, 16, 16, 16))).astype(np.float32))
P
$PY $H/run26.py targets $W/bank $W/targets.npz || exit 1
for k in none own other; do
    R=$W/runs/try_second${k}418_x; rm -rf $R
    $PY $H/run26.py train $k $W/targets.npz $W/bank $R cold 60 30 --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 20 --code-neighbours 127 --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --seed 6 --keep-checkpoints 2>&1 | tail -n 14 | cut -c1-260 || exit 1
done
