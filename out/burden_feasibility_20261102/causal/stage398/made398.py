"""Stage 398, ADDENDUM.md point 1 (described only): what the 11 numbers of a code are made of, beside Wr's codes of the same seeds.   made398.py [old]      -> made.json"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
OLD = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_nb1999_codebatch_predict0_c11_20k_s{}"
FILES = {"new": lambda s: S / f"bundles/new_{s}.npz", "old": lambda s: S.parent / f"stage302/bundles/{OLD.format(s)}.npz"}


def one(job):
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
    from threadpoolctl import threadpool_limits
    kind, seed, view, unit, *people = job
    with np.load(FILES[kind](seed), allow_pickle=True) as b, threadpool_limits(limits=1):
        x, y = b["z_own"].astype(float), b[f"emb_view{view}"][:, unit].astype(float)
        if people:   # check: another person's code
            y = y[np.random.default_rng(0).permutation(len(y))]
        x, y = (x - x.mean(0)) / x.std(0), (y - y.mean()) / y.std()
        folds, squares = KFold(5, shuffle=True, random_state=0), np.stack([x[:, i] * x[:, j] for i, j in combinations_with_replacement(range(8), 2)], 1)
        line = lambda: RidgeCV(np.logspace(-3, 3, 13))
        curve = GridSearchCV(KernelRidge(kernel="rbf"), {"gamma": [.003, .01, .03, .1, .3], "alpha": [1e-3, 1e-2, 1e-1, 1.]}, cv=3)
        r2 = lambda p: float(1 - ((y - p) ** 2).mean() / y.var())
        a = cross_val_predict(line(), x, y, cv=folds)
        return job, [r2(a), r2(cross_val_predict(line(), np.c_[x, squares], y, cv=folds)), r2(cross_val_predict(curve, x, y, cv=folds))]


if __name__ == "__main__":
    kinds = sys.argv[1:] or ["new", "old"]
    jobs = [(k, s, v, u) for k in kinds for s in range(6, 11) for v in (1, 2) for u in range(11)] + [(kinds[-1], 6, 1, u, "shuffled") for u in range(3)]
    with ProcessPoolExecutor(3) as pool:
        got = dict(pool.map(one, jobs))
    names, out = ("straight lines", "lines, squares and products", "curved reader"), {}
    for k in kinds:
        for v, scan in ((1, "T1"), (2, "FLAIR")):
            r = np.array([[got[k, s, v, u] for u in range(11)] for s in range(6, 11)])       # run x number x reader
            out[f"{k} {scan}"] = {n: {"mean over numbers, each run": r[:, :, i].mean(1).round(3).tolist(), "median of runs": round(float(np.median(r[:, :, i].mean(1))), 3)} for i, n in enumerate(names)}
            out[f"{k} {scan}"]["bends (curved minus straight)"] = round(float(np.median((r[:, :, 2] - r[:, :, 0]).mean(1))), 3)
            print(k, scan, json.dumps(out[f"{k} {scan}"]))
    print("people shuffled:", [np.round(got[j], 3).tolist() for j in jobs if len(j) > 4])
    (S / ("made.json" if len(kinds) > 1 else "smoke/made_old.json")).write_text(json.dumps(out, indent=1) + "\n")
