"""Stage 168, E7 (added 9 Dec 11:56, after E1-E6's numbers and before computing this; HANDOFF section 6): how much of
each stage 166 block is factor content? The share of the block's variance (its standardized units) that the seven full
factors explain: cross-fitted kernel ridge (crop_gate's grid and folds, multi-output), test subjects, per view; medians
over blocks and views per run, then over seeds; trained exports against the floors (untrained).

    python explained.py OUT_JSON [--jobs 6]
"""

import json
import sys
from pathlib import Path

import numpy as np

import evaluate as V


def explained(block, z, seed=0):
    """Variance-weighted share of a block's standardized units that a kernel ridge from z predicts out of fold."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict

    y = V.G.standardized(block)
    pred = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), V.G.GRID, cv=3), V.G.standardized(z), y,
                             cv=KFold(5, shuffle=True, random_state=seed))
    keep = y.std(0) > 0
    return float(1 - ((y - pred)[:, keep] ** 2).sum() / (y[:, keep] ** 2).sum())


def one(seed, kind, z):
    meta, code = V.S6.load_blocks(V.export(seed, kind), z)
    return seed, kind, {v: {c: explained(code[v][:, lo:hi], z) for c, (lo, hi) in meta["blocks"].items()}
                        for v in V.VIEWS}


def run(out, jobs=6):
    from joblib import Parallel, delayed

    import factor_map as F

    z = F.factors("test")
    rows = Parallel(n_jobs=jobs, backend="loky")(delayed(one)(s, k, z) for s in V.SEEDS for k in ("trained", "untrained"))
    res = {"per_run": {f"{s}|{k}": r for s, k, r in rows}}
    for kind in ("trained", "untrained"):
        runs = [np.median([x for v in V.VIEWS for x in r[v].values()]) for s, k, r in rows if k == kind]
        res[kind] = float(np.median(runs))
        res[kind + "_g09"] = float(np.median([np.median([r[v]["g09"] for v in V.VIEWS]) for s, k, r in rows if k == kind]))
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"E7: factor-explained share of block variance, median: trained {res['trained']:.2f} (g09 "
          f"{res['trained_g09']:.2f}); floors {res['untrained']:.2f} (g09 {res['untrained_g09']:.2f})")
    return res


if __name__ == "__main__":
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 6
    run(sys.argv[1], jobs)
