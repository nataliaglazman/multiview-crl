"""Before the rules of the follow-up test, second question: how small a difference in steadiness between two whole codes can 165 people settle? Steadiness: the correlation between a person's two visits, averaged over a code's 20 main patterns,
three runs and two scan types. Made-up data only.   python power310b.py PROCS"""
import os, sys, time, warnings; os.environ["PYTHONWARNINGS"] = "ignore"; warnings.filterwarnings("ignore")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import numpy as np
from joblib import Parallel, delayed


def one(ra, rb, seed, n=165, boot=400):
    """Two codes of the same people; `ra`, `rb` their true steadiness. Half of each code's visit-to-visit change is shared by its three runs, and the two codes share half of their stable content."""
    r = np.random.default_rng([311, seed]); w = r.multinomial(n, np.full(n, 1 / n), boot).astype(float); s = {}
    base = r.standard_normal((n, 20))
    for name, rho in (("a", ra), ("b", rb)):
        for view in range(2):
            stable = np.sqrt(.5) * base + np.sqrt(.5) * r.standard_normal((n, 20)); c1, c2 = r.standard_normal((2, n, 20))
            for run in range(3):
                f = lambda c: np.sqrt(rho) * stable + np.sqrt(1 - rho) * (np.sqrt(.5) * c + np.sqrt(.5) * r.standard_normal((n, 20)))
                x, y = f(c1), f(c2); ww = np.vstack((np.ones(n), w)); m = lambda q: ww @ q / n; cxy, vx, vy = m(x * y) - m(x) * m(y), m(x * x) - m(x) ** 2, m(y * y) - m(y) ** 2; s.setdefault(name, []).append((cxy / np.sqrt(vx * vy)).mean(1))
    d = np.mean(s["a"], 0) - np.mean(s["b"], 0); return d[0], *np.percentile(d[1:], [2.5, 97.5])


if __name__ == "__main__":
    t0 = time.time()
    for ra, rb in ((.85, .85), (.88, .85), (.90, .85), (.70, .65), (.65, .65)):
        R = np.array(Parallel(n_jobs=int(sys.argv[1]))(delayed(one)(ra, rb, s) for s in range(100))); print(f"true {ra:.2f} against {rb:.2f}: measured {R[:, 0].mean():+.3f} (sd {R[:, 0].std():.3f}), half-width {((R[:, 2] - R[:, 1]) / 2).mean():.3f}; says 'steadier' (.03 or more, interval above 0) in {np.mean((R[:, 0] >= .03) & (R[:, 1] > 0)):.0%}")
    print(f"{time.time() - t0:.0f} s")
