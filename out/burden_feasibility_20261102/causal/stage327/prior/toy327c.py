"""Stage 327, before its rules: toy327b.py's world again, keeping every feature's own reading, with a finer grid of checkpoints
(the first b worlds stopped at the third of twenty, too early for a learning curve).

  python toy327c.py CASE R WORLDS JOBS OUT.npz      CASE as in toy327.py
OUT: r2 worlds x arm x seed x checkpoint x feature (what lasts first, then what changes) x draws; c the same without features;
lost: each feature's share of spread that two far visits do not share.
"""
import sys, time
import numpy as np
import toy327 as B, toy327b as W
B.STEPS, B.EVERY, DRAWS = 600, 30, 100
def one(seed, case, r):
    X, Y, dY, at = W.world(seed, r); g = np.random.default_rng([1327, seed]); N, ST = B.N, B.ST; w = lambda n: np.vstack([np.ones(n), g.multinomial(n, np.full(n, 1 / n), DRAWS)]).astype(np.float32)
    wh, wt = w(N["held"]), w(N["far"] + N["near"]); order = np.r_[np.arange(ST, Y.shape[1]), np.arange(ST)]; yh = Y[at["held"]].astype(np.float32); t = dY[np.r_[at["far"], at["near"]]].astype(np.float32); r2, c, stops = [], [], []
    for arm in "SF":
        for s in range(B.SEEDS):
            tr = at["train"]; tr = tr[: int(.6 * len(tr))] if arm == "F" and case == "fewer" else tr
            codes, stop = B.train(X, tr, at["val"], arm == "F" and case == "far", 1000 * seed + s + (500 if arm == "F" and case == "twin" else 0), .5 if arm == "F" and case == "noise" else 0.); stops.append(stop)
            for code in codes:
                p, d = B.read(code, Y, dY, at); sw = wh.sum(1)[:, None]; my = wh @ yh / sw; r2.append((1 - (wh @ (yh - p)**2) / (wh @ yh**2 - sw * my**2))[:, order].T)
                sw = wt.sum(1)[:, None]; cov = wt @ (d * t) / sw - (wt @ d / sw) * (wt @ t / sw); var = wt @ (t * t) / sw - (wt @ t / sw)**2; c.append((cov / var).mean(1))
    k = (2, B.SEEDS, B.STEPS // B.EVERY)
    return np.stack(r2).reshape(*k, Y.shape[1], DRAWS + 1).astype(np.float32), np.stack(c).reshape(*k, DRAWS + 1).astype(np.float32), np.array(stops).reshape(k[:2])
if __name__ == "__main__":
    from joblib import Parallel, delayed
    case, r, worlds, jobs, path = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; t0 = time.time()
    R = [one(s, case, r) for s in range(worlds)] if jobs == 1 else Parallel(n_jobs=jobs)(delayed(one)(s, case, r) for s in range(worlds))
    np.savez_compressed(path, r2=np.stack([a for a, _, _ in R]), c=np.stack([b for _, b, _ in R]), stops=np.stack([k for _, _, k in R]), lost=np.r_[np.full(B.T, .005), np.full(B.ST, 1 - r)])
    print(f"c: {case} r {r}: {worlds} worlds, {time.time() - t0:.0f} s", flush=True)
