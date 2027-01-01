"""Stage 360, check on simulated scans, where the truth is known: does the method (core360.py) find and name what was changed? Saved codes, seven factors, 1,000 people, 200 a trial.
  python sim360.py TRIALS CODES(comma) 0|1 [N] [line]      (0 T1, 1 FLAIR; from causal/, with the first try's scripts on PYTHONPATH, which read the same arguments)"""
import sys

import numpy as np

import confusion as C
import core360 as M
import find as F
import name as N


def cell(code, own, z, i, trials, n, singles=True):
    """Counts for one changed factor: found, named right, beyond the list with it ON the list (false alarm), beyond the list with it OFF it, single unit found, single unit named right; and what was named."""
    y, total, units = code
    got, said, rest = np.zeros(6), np.zeros(z.shape[1] + 1, int), [k for k in range(z.shape[1]) if k != i]
    for j in range(trials):
        rng = np.random.default_rng([360, i, j])
        k, t = M.draw(rng, own if own is not None else rng.normal(size=len(z)), len(z), n, 1.0 if own is not None else 0.0)
        out = np.setdiff1d(np.arange(len(z)), k)
        x, name = y[j % len(y)][k], z.shape[1]
        p, w, v, d = M.whole(x, M.shuffled(rng, t), total)
        if p <= M.LEVEL:
            name = int(np.abs(M.fits(M.looks(z[out], y[j % len(y)][out]), w, v, d)).argmax())
        said[name] += 1
        got[:2] += p <= M.LEVEL, name == i
        for q, cols in ((2, list(range(z.shape[1]))), (3, rest)):
            (left,) = M.without(z[k][:, cols], x)
            got[q] += M.whole(left, M.left_labels(rng, t, z[k][:, cols]), total)[0] <= M.LEVEL
        if singles:
            u = units[j % len(units)]
            s = M.unit(u[k], t)
            got[4:] += s is not None, s is not None and M.follows(z[out], u[out, s]) == i
    return got / trials, said


if __name__ == "__main__":
    trials, scan, n = int(sys.argv[1]), ("T1", "FLAIR")[int(sys.argv[3])], int(sys.argv[4]) if len(sys.argv) > 4 else 200
    z, own = N.Zs, [F.e[:, c] for c in F.COL] + [None]
    if len(sys.argv) > 5:  # as on ADNI: what moves is what a straight line on the other measures leaves of a measure
        own = [M.without(np.delete(z, i, 1), z[:, i])[0] for i in range(7)] + [None]
    for w in sys.argv[2].split(","):
        natural = w.endswith(":own")  # main components of scans with their own spread, instead of one scale
        raw = C.get(w.split(":")[0]) if not w.startswith("pca") else [np.load("/tmp/effects_try/base.npz")["pca_" + scan][:, : int(w.split(":")[0][3:])].astype(float)]
        codes = [(x - x.mean(0), (x.var(0)).sum(), 1.0) if natural else M.turn(x) for x in raw]
        code = [c[0] for c in codes], float(np.mean([c[1] for c in codes])), [M.scale(x) for x in raw]
        got = np.array([cell(code, o, z, i, trials, n)[0] for i, o in enumerate(own)])
        for q, what in enumerate(("found", "found and named right", "beyond the list, it is ON the list", "beyond the list, it is NOT on the list", "one unit: found", "one unit: found and named right")):
            print("%-11s %-5s %-39s" % (w, scan, what) + "".join("%7.2f" % v for v in got[:7, q]) + " | mean %.3f lowest %.2f | shuffled %.3f" % (got[:7, q].mean(), got[:7, q].min(), got[7, q]), flush=True)
