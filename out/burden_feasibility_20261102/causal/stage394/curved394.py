"""Stage 394, a look after the reading (no rule): how much of the second networks' numbers do the first code's numbers predict by a curve, and do the seven known factors? New people, five folds; beside a plain copy and stage 392's straight line."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import score394 as Z

sys.path.insert(0, str(Z.D / "causal" / "stage96"))


def one(job):
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
    from threadpoolctl import threadpool_limits
    from nonlinear_complete import GRID
    label, x, y = job
    s = lambda v: (v - v.mean(0)) / v.std(0)
    with threadpool_limits(limits=1):
        p = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3), s(x), s(y), cv=KFold(5, shuffle=True, random_state=0))  # one setting for all numbers
    return label, float((1 - ((s(y) - p) ** 2).mean(0)).mean())


jobs = []
for a, c in Z.FIRST.items():
    x, p, w = (Z.of(Z.S / "bundles" / f"{n}.npz") for n in (Z.WR.format(a), Z.P.format(a, c), Z.WR.format(c)))
    z = np.delete(x["z_content"], 3, 1).astype(float)
    for v, key in Z.KEYS:
        jobs += [((n, a, v), i.astype(float), o[key].astype(float)) for n, i, o in (("P from A", x[key], p), ("C from A", x[key], w), ("P from the seven factors", z, p), ("C from the seven factors", z, w))]
with ProcessPoolExecutor(6) as pool:
    r = dict(pool.map(one, jobs))
for n in dict.fromkeys(k[0] for k in r):
    print(n, " ".join(f"{v:.2f}" for k, v in r.items() if k[0] == n), f"mean {np.mean([v for k, v in r.items() if k[0] == n]):.3f}")
