"""Stage 326, before the rules (no training; GPU): the untrained floor of the width control, one whole-brain network with 128
units, read with one kernel and as sixteen blocks of 8 units; and of ten untrained 11-unit whole-brain networks' stand-in
(the three made, joined). From the repository root: python wide326.py CODES.npz ..."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read326 as R  # noqa: E402

for path in sys.argv[1:]:
    with np.load(path) as f:
        names, own = json.loads(str(f["names"])), f["own"].astype(np.float64)
        codes = {k: f[k].astype(np.float64) for k in f.files if k.startswith("w")}
    lost = [n for n in ("sulcal", "spot") if n in names]
    for label, blocks in (("one kernel", [128]), ("16 blocks of 8", [8] * 16)):
        low = np.array([np.min([R.read_gpu(codes[f"w128_s{s}"][v], own, blocks) for v in (0, 1)], axis=0) for s in (6, 7, 8)])
        print(f"{Path(path).name} untrained whole brain, 128 units, {label}: " + "; ".join(f"{n} " + " ".join(f"{x:.2f}" for x in low[:, names.index(n)]) for n in lost), flush=True)
    joined = np.min([R.read_gpu(np.hstack([codes[f"w11_s{s}"][v] for s in (6, 7, 8)]), own, [11] * 3) for v in (0, 1)], axis=0)
    print(f"{Path(path).name} untrained, three 11-unit networks joined: " + "; ".join(f"{n} {joined[names.index(n)]:.2f}" for n in lost), flush=True)
