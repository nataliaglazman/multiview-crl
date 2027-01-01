"""Before the rules of the follow-up test: with 165 people (and 266 others to fit on), how well can we measure the share of a model's extra content that comes back at another visit? Made-up data only.
The extra content repeats across training runs at R2 .20, as stage 291 found on real scans. `keep` is the true share that comes back.   python power310.py PROCS"""
import os, sys, time, warnings; os.environ["PYTHONWARNINGS"] = "ignore"; warnings.filterwarnings("ignore")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import numpy as np
from joblib import Parallel, delayed
K, RUNS, FIT, TEST, BOOT = 20, 3, 266, 165, 400


def ridge_map(x, y):
    from sklearn.linear_model import RidgeCV
    m = RidgeCV(alphas=np.logspace(-2, 4, 13), alpha_per_target=True).fit(x, y); return lambda a: m.predict(a)


def draw(keep, seed, h=.5, n=TEST):
    r = np.random.default_rng([310, seed]); tot = np.zeros((2, n)); r2 = []  # per person: agreement at the same visit, at the other visit
    for view in range(2):
        rot = [np.linalg.qr(r.standard_normal((K, K)))[0] for _ in range(RUNS)]; see = lambda g: [np.sqrt(h) * g @ rot[i] + np.sqrt(1 - h) * r.standard_normal(g.shape) for i in range(RUNS)]
        f = see(r.standard_normal((FIT, K))); g1 = r.standard_normal((n, K)); g2 = keep * g1 + np.sqrt(1 - keep**2) * r.standard_normal((n, K)); a, b = see(g1), see(g2)
        for i in range(RUNS):
            for j in range(RUNS):
                if i == j: continue
                q = ridge_map(f[j], f[i])
                for one, two in ((a, b), (b, a)):  # both directions in time
                    p = q(one[j]); p = p - p.mean(0); y1, y2 = one[i] - one[i].mean(0), two[i] - two[i].mean(0); tot[0] += (y1 * p).sum(1); tot[1] += (y2 * p).sum(1); r2.append(1 - ((y1 - p) ** 2).sum() / (y1**2).sum())
    w = r.multinomial(n, np.full(n, 1 / n), BOOT); s = (w @ tot[1]) / (w @ tot[0]); lo, hi = np.percentile(s, [2.5, 97.5]); return tot[1].sum() / tot[0].sum(), lo, hi, np.mean(r2)


word = lambda c, lo, hi: "comes back" if c >= .5 and lo > .25 else "does not" if c < .25 and hi < .5 else "partly"
if __name__ == "__main__":
    t0 = time.time()
    for n in (TEST, 92):
        for keep in (0, .25, .4, .5, .6, .75, 1):
            R = Parallel(n_jobs=int(sys.argv[1]))(delayed(draw)(keep, s, n=n) for s in range(60)); R = np.array(R); W = [word(*x[:3]) for x in R]
            print(f"{n:3d} people, true share {keep:4.2f}: measured {R[:, 0].mean():+.2f} (sd {R[:, 0].std():.2f}), interval half-width {((R[:, 2] - R[:, 1]) / 2).mean():.2f}, same-scan R2 {R[:, 3].mean():.2f} | " + ", ".join(f"{w} {W.count(w)}" for w in ("comes back", "partly", "does not")))
    print(f"{time.time() - t0:.0f} s")
