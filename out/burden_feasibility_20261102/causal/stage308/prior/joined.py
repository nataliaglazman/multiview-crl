"""Known before the rules: do several whole-brain codes trained WITH the shortcut, side by side at about 128 units a scan, win back what one of them lost? Stage 307's saved codes, no training.   python joined.py bias|read PROCS"""
import json, sys, time
import score as C
import numpy as np
from joblib import Parallel, delayed
S = C.S; J = {"shortcut, ten 13-unit codes joined (130)": ([f"random13_s{s}" for s in range(46, 56)], 13), "shortcut, nine 12-16-unit codes joined (126)": ([f"random{w}_s{s}" for w in (12, 14, 16) for s in (42, 3, 4)], 14), "no shortcut, thirteen 10-unit codes joined (130)": ([f"fixed10_s{s}" for s in (*range(66, 76), 36, 37, 38)], 10)}


def joined(k):
    f = lambda x: (x - x.mean(0)) / x.std(0); v = [S.load(n)[2] for n in J[k][0]]; return np.column_stack([f(c[h]) for h in ("T1", "FLAIR") for c in v])


def bias(k, part, ts):
    z = S.load("fixed10_s66")[0]; x = joined(k); x = np.column_stack(((z - z.mean(0)) / z.std(0), x)) if part == "true" else x; return k, part, [S.error(z, S.SIX, t, x) for t in ts]


def read(k):
    z, own, _ = S.load("fixed10_s66"); r, _ = C.reader(joined(k), np.column_stack([own] + [S.score(z, S.SIX, t) for t in S.T]), J[k][1]); return k, r[:7].tolist(), float((1 - r[7:]).mean())


if __name__ == "__main__":
    t0 = time.time(); what, procs = sys.argv[1], int(sys.argv[2])
    if what == "read":
        for k, o, u in Parallel(n_jobs=procs)(delayed(read)(k) for k in J): print(f"{k}: " + "  ".join(f"{n} {v:.2f}" for n, v in zip(S.NAMES, o)) + f" | unread share {u:.3f}")
    else:
        R = {}
        for k, p, e in Parallel(n_jobs=procs)(delayed(bias)(k, p, range(a, a + 20)) for p in ("code", "true") for k in J for a in range(0, 100, 20)): R.setdefault((k, p), []).extend(e)
        for (k, p), e in R.items(): print(f"{k}, {'code' if p == 'code' else 'code + true factors'}: bias {np.mean(e):+.3f}; one study's error {np.sqrt(np.mean(np.square(e))):.3f}")
    print(f"{time.time() - t0:.0f} s")
