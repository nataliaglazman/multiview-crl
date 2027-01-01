"""The partly linear test on the true values and on saved codes, with and without noise beside them. Nothing about the detail is seen."""
import sys, time
import numpy as np, simn418 as N, est418 as E
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
r = np.random.default_rng(5)
def one(a):
    from threadpoolctl import threadpool_limits
    import cost303 as B
    case, what, n = a
    z, own, adj, names = N.truth(case); j = names.index(N.CASES[case][0]); t0 = time.time()
    f = lambda d, i: N.code(d[min(d)][i])[0]["T1"]
    x = {"truth": z, "truth less factor": np.delete(z, j, 1), "missing": f(N.CASES[case][2], 0), "missing b": f(N.CASES[case][2], 1), "complete": f(N.CASES[case][3], 0), "complete b": f(N.CASES[case][3], 1)}[what]
    x = [x] + ([np.random.default_rng(5).normal(size=(1000, n))] if n > 0 else [z[:, [j]] + .3 * np.random.default_rng(6).normal(size=(1000, 1))] if n < 0 else [])
    with threadpool_limits(limits=1):
        folds = B.folds_for(1000); p = [E.chosen(s, np.c_[s["w"], N.joined(x)], folds) for s in (B.studies(z, t, j)["on"] for t in range(100))]; t1 = time.time()
        q = [B.fit(s, np.c_[s["w"], N.joined(x)], folds, 3)[0] for s in (B.studies(z, t, j)["on"] for t in range(100))]
    return f"{case} {what} +{n}: chosen {np.mean(p):+.3f} (a study {np.std(p):.3f}); paper's {np.mean(q):+.3f} ({np.std(q):.3f}); {t1-t0:.0f} s, {time.time()-t1:.0f} s"
if __name__ == "__main__":
    jobs = [(c, w, n) for c in ("sulcal 40%", "spot") for w, ns in (("truth", (0, 128)), ("truth less factor", (0, 128, -1)), ("missing", (0, 128, 512, -1)), ("missing b", (0,)), ("complete", (0, 128)), ("complete b", (0,))) for n in ns]
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as p:
        for x in p.map(one, jobs): print(x, flush=True)
