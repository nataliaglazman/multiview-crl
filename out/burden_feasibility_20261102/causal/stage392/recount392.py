"""Stage 392: the answer counted again by stage 384's second program (recount384.py: its own reader, averages and intervals), its columns centred as in repair384.py (these codes need no centring; it changes nothing).

  python recount392.py fit O ADNI ARM          python recount392.py compare O
"""
import json
import sys
from pathlib import Path

import numpy as np

import recount384 as R

R.SAVED = {"A": "stage330/joined/F16_s42", "C1": "stage330/joined/F16_s1", "C2": "stage330/joined/F16_s2", "P": "stage392/joined/P_s1"}
R.ARMS = {"AP": ["A P"], "AC1": ["A C1"], "AC2": ["A C2"]}

what, o = sys.argv[1], Path(sys.argv[2])
if what == "fit":
    (o / "fits").mkdir(exist_ok=True)
    if not (o / f"fits/{sys.argv[4]}.npy").exists():
        R.fit(o, Path(sys.argv[3]), sys.argv[4], 0, o / f"fits/{sys.argv[4]}.npy")
else:
    x = {k: np.load(o / f"fits/{k}.npy").mean(1) for k in R.ARMS}
    d = x["AP"] - (x["AC1"] + x["AC2"]) / 2
    v, r = [float(d[0]), *(float(p) for p in np.percentile(d[1:], [2.5, 97.5]))], json.loads((o / "result.json").read_text())
    word = "NO BETTER THAN A SECOND COPY" if v[1] <= 0 else "HELPS" if v[0] >= .010 else "HELPS A LITTLE"
    far = max(abs(a - b) for a, b in zip(v, next(iter(r["D"].values()))))
    ok = bool(far <= 1e-3 and word == r["word"])
    (o / "again.json").write_text(json.dumps({"agrees": ok, "largest distance": far, "D": v, "word": word}, indent=1))
    print("COUNTED AGAIN", ok, f"{far:.1e}", v, word, flush=True)
