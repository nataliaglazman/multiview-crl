"""A made-up world in which the step costs as little reading as on ADNI (known: 2% of N+P's reading at .65 trips): the volumes need the better shared patterns more. Codes otherwise as world499."""
from cal4 import *
import score499 as F, other492 as B, score431 as R, read384 as Q, score260
from types import SimpleNamespace
STUDY = np.repeat(np.arange(4), (708, 351, 230, 65)); WH = np.eye(4)[STUDY]; FO = S.folds(STUDY)[:1]; N = N0 + N1; grid = score260.GRIDS["wide"]
def go(top, low, power, more, noise):
    t0 = time.time()
    def patterns(scanners, r):
        n, m = N, len(STUDY); k = W.A + W.B; new = np.arange(n + m) >= n
        fall = lambda q, p: np.arange(1, q + 1) ** -p / np.sqrt((np.arange(1, q + 1) ** (-2.0 * p)).sum())
        size, rho = np.r_[fall(W.A, .7), fall(W.B, .4)], np.r_[np.linspace(.95, .35, W.A), r.permutation(np.linspace(top, low, W.B))]
        W.RHO = rho
        return r.standard_normal((n + m, k)) * np.sqrt(rho) * size, [r.standard_normal((n + m, k)) * np.sqrt(1 - rho) * size for _ in range(2)], new
    def volumes(world, shared, own, r, k):
        unit = lambda x: x / x.std(0); w = W.RHO ** power; a, b = slice(0, W.A), slice(W.A, W.A + W.B)
        mix = lambda x, on, w: x[:, on] * w @ r.standard_normal((on.stop - on.start, k)) / np.sqrt((w ** 2).sum())
        s, o = unit(mix(unit(shared), b, w[b])), unit(mix(unit(own[0]), b, 1 + 0 * w[b]) + mix(unit(own[1]), b, 1 + 0 * w[b]))
        q = {"shared": s, "one": o, "mixed": (s + o) / 2 ** .5, "nothing": 0}[world]
        return unit(mix(unit(shared), a, w[a])) + more * q + noise * r.standard_normal((len(shared), k))
    W.patterns = patterns
    got, shared, own_, _ = joins("same"); x = blocks({k: v for k, v in got.items() if k[0] != "U"})
    a = {q: agree_272(x[q])[0] for q in ("N", "NN", "P")}; path = agree_272(x["NP"], T)
    y = np.hstack([volumes(w, shared, own_, np.random.default_rng([499, 7]), 40) for w in ("shared", "mixed", "one", "nothing")])[N:]
    p = SimpleNamespace(study=STUDY, where=WH); fit, out = FO[0]; y = S.without(WH, y, fit); y /= y[fit].std(0); r2 = lambda g: (1 - ((y[out] - g) ** 2).sum(0) / (y[out] ** 2).sum(0)).reshape(4, -1).mean(1)
    def norm(z):
        z = [S.without(WH, v, fit) for v in z]; z = [v / v[fit].std(0) for v in z]; return [S.without(WH, v, fit) for v in z]
    def all_(z):
        z = norm(z); us = R.two_steps(R.ready(Q.kernel_of(sum(v @ v.T for v in z), 2 * z[0].shape[1], fit, out, grid), p, fit, 0), y[fit], grid["ridge"])[0]
        q = [B.crossed(z[1 - v], z[v], WH, fit, out) for v in range(2)]
        return float(np.mean([1 - i.sum() / j.sum() for i, j in q])), r2(us), sum(r2(F.by_the_other(z[v], z[1 - v], y[fit], fit, out, R.own_share(p, fit), grid)[0]) for v in range(2)) / 2
    f = lambda l: " ".join(f"{v:.3f}" for v in l); step = F.learned(x["NP"], np.arange(N0, N)); new = lambda z: [v[N:] for v in z]
    nn, np0 = all_(new(x["NN"])), all_(new(x["NP"])); at = [(t, all_(new(F.after(step, t)))) for t in (.25, .5, .8)]
    return (f"== rho {top}-{low} power {power} more {more} noise {noise}: 272: N {a['N']:.3f} NN {a['NN']:.3f} P {a['P']:.3f} NP {f(path)}\n   four studies: NN {nn[0]:.3f} usual {f(nn[1])} other {f(nn[2])}\n   NP {np0[0]:.3f} usual {f(np0[1])} other {f(np0[2])}\n"
            + "\n".join(f"   {t} trips {q[0]:.3f} usual {f(q[1])} other {f(q[2])}" for t, q in at) + f"\n   {time.time() - t0:.0f} s")
if __name__ == "__main__":
    from joblib import Parallel, delayed
    todo = [(.95, .1, 8, 1.2, 1.2), (.95, .1, 12, 1.2, 1.2), (.95, .1, 8, 1.8, 1.2)]
    print(KNOWN, flush=True)
    for s in Parallel(n_jobs=int(sys.argv[1]), return_as="generator_unordered")(delayed(go)(*k) for k in todo): print(s, flush=True)
