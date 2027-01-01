"""Do reader300.py's numbers depend on the ends of its grid? The same readers with the kernel settings and the penalty
extended downwards (c from .001, block c from .003, penalty from 1e-6), one seed per arm, against run/reader.json.
    python out/burden_feasibility_20261102/causal/stage300/reader300_ends.py [--jobs 9]"""
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reader300 as R  # noqa: E402

C_ALL, C_BLOCK, ALPHAS = (0.001, 0.003) + R.C_ALL, (0.003, 0.01) + R.C_BLOCK, (1e-6, 1e-5) + R.ALPHAS


def one(label, view, code, own, width):
    R.C_ALL, R.C_BLOCK = C_ALL, C_BLOCK  # read by kernels(); set in the worker
    return label, view, R.read(code, own, width, whole_only=len(C_ALL), alphas=ALPHAS)


if __name__ == "__main__":
    ref = np.load(R.SW.REF, allow_pickle=True)
    own = np.asarray(ref["z_own"], np.float64)
    codes, kept = R.arms(ref), json.loads((HERE / "run" / "reader.json").read_text())
    pick = ["g10_s66", "g128_s166", "er_s166", "swap_s166", "r_s166", "rrand_s166", "r285_s166"]
    rows = Parallel(n_jobs=9)(delayed(one)(l, v, codes[l][0][i], own, codes[l][1]) for l in pick for i, v in enumerate(R.VIEWS))
    new = {}
    for l, v, r in rows:
        new.setdefault(l, {})[v] = r
    for reader in ("wide", "blocks"):
        print(f"\nreader {reader}: weaker view, extended grid (change from run/reader.json)")
        for l in pick:
            low = lambda d, f: min(d[l][v][reader]["own_r2"][f] for v in R.VIEWS)
            print(f"  {l:11s} " + "  ".join(f"{f} {low(new, f):+.3f} ({low(new, f) - low(kept, f):+.3f})" for f in R.NAMES))
