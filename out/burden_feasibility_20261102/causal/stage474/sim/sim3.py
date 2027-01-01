# the stage's own functions on made-up codes: is the path what we want, and does learning by heart mislead it?
import sys
import numpy as np
sys.path.insert(0, "..")
import align474 as M
sys.path.insert(0, str(M.C / "stage471"))
import look471  # noqa: the folders of the older programs
from sim import made, ridge_loo


def run(tied, memo, own, seed, n_t=710):
    x, y, held, _ = made(seed, tied, memo, n_t=n_t, own=own)
    n = len(held)
    train, new = np.flatnonzero(~held), np.flatnonzero(held)
    parts = np.array_split(np.random.default_rng(0).permutation(n), 5)
    z = [M.scaled(a, train) for a in x]
    rows = {}
    for o in parts:
        fit = np.setdiff1d(np.arange(n), o)
        N, t = np.intersect1d(new, fit), np.intersect1d(new, o)
        for naive in (False, True):
            s = M.Step(z, train, N, naive)
            for q, v in ([("untouched", (0,))] + list(M.PATHS.items())) if not naive else [("trip", (1,))]:
                for much in v:
                    c = z if q == "untouched" else s.change(q, much)
                    a = M.agreement(c, N, t)
                    k = np.hstack([M.scaled(i, fit) for i in c])
                    g = ridge_loo(k, y, fit, t)
                    rows.setdefault(("naive " if naive else "") + f"{q} {much}", []).append((a[0, :, 0].sum(1), a[0, :, 1].sum(1), a[1, :, 0].sum(1), a[1, :, 1].sum(1), ((y[t] - g) ** 2).sum(), ((y[t] - y[fit].mean(0)) ** 2).sum()))
            rows.setdefault("  lam" + (" naive" if naive else ""), []).append(s.lam)
    print("tied", tied, "memo", memo, "own", own, "seed", seed)
    for k, v in rows.items():
        if "lam" in k:
            print("  ", k, np.round(np.median(v, 0), 4))
            continue
        m1, s1, m2, s2, e, t = [np.sum([r[i] for r in v], 0) for i in range(6)]
        print(f"   {k:16s} agreement {np.mean(1 - m1 / s1):.3f}  64 directions {np.mean(1 - m2 / s2):.3f}  reading {1 - e / t:.3f}", flush=True)


for a in ((True, 1.5, 1., 1), (False, .6, 1., 1)):
    run(*a)
