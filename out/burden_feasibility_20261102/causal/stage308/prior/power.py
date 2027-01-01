"""Before the rules: how small a difference can the main measure settle? The rule's own interval (draws over codes and studies), on codes that already exist, with 100, 200 and 400 studies. No training.   python power.py PROCS"""
import json, sys, time
import scale as K
import numpy as np
from joblib import Parallel, delayed
C, S, J2 = K.C, K.S, K.J2
GROUPS = {"whole, plain scans": [f"whole_s{s}" for s in (166, 167, 168)], "regions, plain scans": [f"region_s{s}" for s in (166, 167, 168)], "joined ten, shortcut scans": ["10|0", "10|1"], "one 13-unit code, shortcut scans": ["one|random13_s46", "one|random13_s50", "one|random13_s55"]}


def errors(k, ts):
    z = S.load("fixed10_s66")[0]; x = S.load(k[4:])[2]["both"] if k.startswith("one|") else K.code(k); return k, list(ts), [S.error(z, S.SIX, t, x) for t in ts]


def interval(a, b, n, draws=10000):
    r = np.random.default_rng(308); a, b = a[:, :n], b[:, :n]; d = np.empty(draws)
    for q in range(draws): s = r.integers(0, n, n); d[q] = a[np.ix_(r.integers(0, len(a), len(a)), s)].mean() - b[np.ix_(r.integers(0, len(b), len(b)), s)].mean()
    return a.mean() - b.mean(), *np.percentile(d, [2.5, 97.5])


if __name__ == "__main__":
    t0 = time.time(); E = {}
    for k, ts, e in Parallel(n_jobs=int(sys.argv[1]), batch_size=1)(delayed(errors)(k, range(a, a + 40)) for g in GROUPS.values() for k in g for a in range(0, 400, 40)): E.setdefault(k, {}).update(zip(ts, e))
    E = {k: [v[t] for t in range(400)] for k, v in E.items()}; json.dump(E, open(C.H / "power.json", "w")); M = {g: np.array([E[k] for k in ks]) for g, ks in GROUPS.items()}
    for g, m in M.items(): print(f"{g:34s} bias, 400 studies {m.mean():+.3f}; codes {np.round(m.mean(1), 3).tolist()}; one study {np.sqrt((m**2).mean(1)).mean():.3f}")
    for a, b in (("regions, plain scans", "whole, plain scans"), ("one 13-unit code, shortcut scans", "whole, plain scans"), ("joined ten, shortcut scans", "regions, plain scans")):
        for n in (100, 200, 400): d, lo, hi = interval(M[a], M[b], n, 4000); print(f"{a} minus {b}, {n} studies: {d:+.3f} [{lo:+.3f}, {hi:+.3f}], half-width {(hi - lo) / 2:.3f}")
    print(f"{time.time() - t0:.0f} s")
