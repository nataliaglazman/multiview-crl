"""The whole of stage 474 on made-up codes for every network, with a quick stand-in for the slow reader: do the writer and the answer fit together?"""
import multiprocessing as mp, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import align474 as M
import look471 as L
M.O = pathlib.Path(sys.argv[1])
import read420 as A, bias304 as F
def quick(p, w, m, k, wide):
    pred = np.zeros(m.shape)
    for f, (fit, out) in enumerate(p.folds):
        e, u = np.linalg.eigh(k[f][np.ix_(fit, fit)]); e = np.maximum(e, 0)
        pred[out] = m[fit].mean(0) + k[f][np.ix_(out, fit)] @ (u @ ((u.T @ (m[fit] - m[fit].mean(0))) / (e + wide * .3)[:, None]))
    return F.unread(w, m[p.held], pred[p.held])
M.reading = quick
M.swapped = lambda p, w, m, c, a, b: quick(p, w, m, np.stack([M.gram(x[a], f) for x, (f, _) in zip(c, p.folds)]), 512)
def job(n):
    kind, seed = n
    r = np.random.default_rng([hash(kind) % 1000, seed]); n_ = len(p.held)
    y = (p.y - p.y.mean(0)) / p.y.std(0)
    c = np.hstack([y @ r.normal(size=(253, 60)) / 16, r.normal(size=(n_, 60))])
    q = lambda m: np.linalg.qr(r.normal(size=(512, m)))[0].T
    W = q(120); own = {"one": .3, "big": .6, "cross": .5}.get(kind, .8)
    code = np.stack([(c + own * r.normal(size=c.shape)) * np.exp(-np.arange(120) / 40) @ W + r.normal(size=(n_, 80)) * own @ q(80) + .02 * r.normal(size=(n_, 512)) for _ in range(2)]).astype(np.float32)
    np.savez(M.O / f"local/{kind}_{seed}.npz", clean=code)
    M.as_before(kind, seed, p); M.one(kind, seed, p)
if __name__ == "__main__":
    for x in ("local", "parts", "before"): (M.O / x).mkdir(parents=True, exist_ok=True)
    p = L.people(); t = time.time()
    with mp.get_context("fork").Pool(8) as pool: pool.map(job, M.NETS, chunksize=1)
    print("made", round(time.time() - t), "s")
    import answer474
    answer474.answer(M.O, M.O / "results")
