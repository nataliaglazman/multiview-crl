"""Stage 319, before its rules: which differences in steadiness between arms S and F can 134 people settle? Made-up data only.
The simulated codes are stage 310's (causal/stage310/prior/power310b.py, one(), copied); here n = 134 and three verdicts:
'steadier' (difference .03 or more, interval above 0, every run on the same side), 'no difference' (interval inside +-.03),
'unresolved' (anything else).   python power319.py PROCS"""
import os, sys, time, warnings; os.environ["PYTHONWARNINGS"] = "ignore"; warnings.filterwarnings("ignore")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import numpy as np
from joblib import Parallel, delayed


def one(ra, rb, seed, n=134, boot=400):
    r = np.random.default_rng([311, seed]); w = r.multinomial(n, np.full(n, 1 / n), boot).astype(float); s = {}
    base = r.standard_normal((n, 20))
    for name, rho in (("a", ra), ("b", rb)):
        for view in range(2):
            stable = np.sqrt(.5) * base + np.sqrt(.5) * r.standard_normal((n, 20)); c1, c2 = r.standard_normal((2, n, 20))
            for run in range(3):
                f = lambda c: np.sqrt(rho) * stable + np.sqrt(1 - rho) * (np.sqrt(.5) * c + np.sqrt(.5) * r.standard_normal((n, 20)))
                x, y = f(c1), f(c2); ww = np.vstack((np.ones(n), w)); m = lambda q: ww @ q / n; cxy, vx, vy = m(x * y) - m(x) * m(y), m(x * x) - m(x) ** 2, m(y * y) - m(y) ** 2; s.setdefault(name, []).append((cxy / np.sqrt(vx * vy)).mean(1))
    a, b = np.array(s["a"]).reshape(2, 3, -1), np.array(s["b"]).reshape(2, 3, -1)
    runs = (a.mean(0) - b.mean(0))[:, 0]; d = a.mean((0, 1)) - b.mean((0, 1)); lo, hi = np.percentile(d[1:], [2.5, 97.5]); return d[0], lo, hi, runs.min(), runs.max()


if __name__ == "__main__":
    t0 = time.time()
    print("134 people, 20 patterns, 3 runs an arm, both scan types; 200 made-up data sets each")
    for ra, rb in ((.85, .85), (.86, .85), (.87, .85), (.88, .85), (.90, .85), (.70, .70), (.75, .70)):
        R = np.array(Parallel(n_jobs=int(sys.argv[1]))(delayed(one)(ra, rb, s) for s in range(200))); d, lo, hi, a, b = R.T
        steadier = (d >= .03) & (lo > 0) & (a > 0); same = (lo > -.03) & (hi < .03); worse = (d <= -.03) & (hi < 0) & (b < 0)
        print(f"true {ra:.2f} against {rb:.2f}: measured {d.mean():+.3f} (sd {d.std():.3f}), half-width {((hi - lo) / 2).mean():.3f}; steadier {np.mean(steadier):.0%}, no difference {np.mean(same):.0%}, less steady {np.mean(worse):.0%}, unresolved {np.mean(~steadier & ~same & ~worse):.0%}")
    print(f"{time.time() - t0:.0f} s")
