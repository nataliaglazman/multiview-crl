"""Two families of made-up worlds, six kinds of scanners, two steps, two ways to set the other scan type's reader; study size, two folds, 40 volumes a world of volumes.
hard: world499's 300 weak patterns, training people known by heart (.6). mild: tune.py's base (what volumes need is loud and well shared, 300 patterns of junk), closer to how the real reader behaves on ADNI."""
import sys, time
import numpy as np
from types import SimpleNamespace
from cal4 import *
import tune, other492 as B, score463 as K, score431 as R, read384 as Q, score260, reader as Z
WORLDS = ("shared", "mixed", "one", "nothing"); grid = score260.GRIDS["wide"]; RIDGE = np.logspace(-3, 7, 21); STUDY = np.repeat(np.arange(4), (708, 351, 230, 65)); N = N0 + N1
f = lambda l: " ".join(f"{v:+.3f}" for v in l)
def curve(at, own):
    for i, t in enumerate(T[:len(at)]):
        if at[i] >= own: return 0. if i == 0 else T[i - 1] + (t - T[i - 1]) * (own - at[i - 1]) / (at[i] - at[i - 1])
def mild(scanners, c=tune.BASE, seeds=(42, 1), k_=40):
    n, m = N, len(STUDY); r = np.random.default_rng([499, 1]); new = np.arange(n + m) >= n
    fall = lambda q, p: np.arange(1, q + 1) ** -p / np.sqrt((np.arange(1, q + 1) ** (-2.0 * p)).sum())
    k = dict(A=c["ka"], B=c["kb"], O=c["ko"], J=c["kj"])
    rho = dict(A=np.linspace(*c["ra"], k["A"]), B=np.linspace(*c["rb"], k["B"]), O=np.zeros(k["O"]), J=r.permutation(np.linspace(*c["rj"], k["J"])))
    size = dict(A=fall(k["A"], c["pa"]), B=fall(k["B"], c["pb"]), O=fall(k["O"], .3), J=fall(k["J"], c["pj"]))
    def there(g):
        if g == "O": return rho[g]
        if scanners == "less": return .6 * rho[g]
        if scanners == "better": return 1 - .5 * (1 - rho[g])
        if scanners == "swapped" and g in "BJ": return np.where(r.permutation(k[g]) % 2 == 0, .9, .25)
        return rho[g]
    much = {g: np.where(new[:, None], there(g), rho[g]) for g in k}
    sh = {g: r.standard_normal((n + m, k[g])) * np.sqrt(much[g]) for g in k}; ow = {g: [r.standard_normal((n + m, k[g])) * np.sqrt(1 - much[g]) for _ in range(2)] for g in k}
    def code(loud, noise, g, wide=512):
        load = {q: g.standard_normal((k[q], wide)) * size[q][:, None] * w for q, w in loud.items()}; away = {q: g.standard_normal((2, k[q], wide)) * size[q][:, None] * w for q, w in loud.items()}; out = []
        for v in range(2):
            x = sum((sh[q] + ow[q][v]) @ load[q] for q in loud)
            if scanners in ("moved", "more"): x[new] = sum(sh[q] @ load[q] + ow[q][v] @ away[q][v] + (ow[q][v] @ load[q] if scanners == "more" else 0) for q in loud)[new]
            x += noise * g.standard_normal(x.shape); x[new] += .5 * g.standard_normal((4, wide))[STUDY]; out.append(x)
        out = np.stack(out); mid = out[:, :N0].mean(0); out[:, :N0] += c["heart"] * (mid - out[:, :N0]); return list(out)
    got = {}
    for s in seeds:
        got["N", s] = E.answers([E.trainers(v, slice(0, N0)) for v in code(dict(A=1, J=c["jN"]), c["nN"], np.random.default_rng([1, s]))], *layer(s))
        got["P", s] = code(dict(A=c["aP"], B=c["bP"], O=c["oP"], J=c["jP"]), c["nP"], np.random.default_rng([2, s]))
    unit = lambda x: x / x.std(0); g = np.random.default_rng(7)
    mix = lambda x, p: x @ (g.standard_normal((x.shape[1], k_)) * (np.arange(1, x.shape[1] + 1) ** -p)[:, None])
    a, b, o = unit(mix(unit(sh["A"]), .3)), unit(mix(unit(sh["B"]), .1)), unit(mix(ow["O"][0], .1) + mix(ow["O"][1], .1)); e = g.standard_normal((n + m, k_))
    return got, np.hstack([a + c["cB"] * q + c["ny"] * e for q in (b, (b + o) / 2 ** .5, o, 0 * b)])[N:]
def go(family, scanners):
    t0 = time.time()
    if family == "hard":
        got, shared, own_, _ = joins(scanners); y = np.hstack([W.volumes(w, shared, own_, np.random.default_rng([499, 7]), 40) for w in WORLDS])[N:]
    else:
        got, y = mild(scanners)
    x = blocks({k: v for k, v in got.items() if k[0] != "U"})
    p = SimpleNamespace(study=STUDY, where=np.eye(4)[STUDY], folds=S.folds(STUDY)[:2])
    def norm(z, fit):
        w = [S.without(p.where, v, fit) for v in z]; w = [v / (v[fit].std(0) + 1e-12) for v in w]; return [S.without(p.where, v, fit) for v in w]
    def ag(z):
        fit, out = p.folds[0]; w = norm(z, fit); m = [B.crossed(w[1 - v], w[v], p.where, fit, out) for v in range(2)]
        return float(np.mean([1 - q[0].sum() / q[1].sum() for q in m]))
    ts = [S.without(p.where, y, fit) for fit, _ in p.folds]; ts = [t / t[fit].std(0) for t, (fit, _) in zip(ts, p.folds)]
    truth = np.vstack([t[out] for t, (_, out) in zip(ts, p.folds)])
    r2 = lambda g: (1 - ((truth - np.vstack(g)) ** 2).sum(0) / (truth ** 2).sum(0)).reshape(4, -1).mean(1)
    def all_(z):
        us, same, other = [], [[], []], [[], []]
        for t, (fit, out) in zip(ts, p.folds):
            w, wide, own = norm(z, fit), z[0].shape[1], p.where[fit] @ (1 / p.where[fit].sum(0))
            us.append(R.two_steps(R.ready(Q.kernel_of(sum(v @ v.T for v in w), 2 * wide, fit, out, grid), p, fit, 0), t[fit], grid["ridge"])[0])
            for v in range(2):
                u = w[v].copy(); u[out] = w[1 - v][out]
                same[v].append(R.two_steps(R.ready(Q.kernel_of(u @ u.T, wide, fit, out, grid), p, fit, 0), t[fit], grid["ridge"])[0])
                other[v].append(Z.read(w[v], w[1 - v], t[fit], fit, out, own, RIDGE)[0])
        return r2(us), (r2(same[0]) + r2(same[1])) / 2, (r2(other[0]) + r2(other[1])) / 2
    new = lambda k: [v[N:] for v in x[k]]
    goal = ag(new("NN")); few = M.Step([M.scaled(v[N0:], np.arange(N1)) for v in x["NP"]], np.arange(N1), None, naive=True)
    old = M.Step([M.scaled(v, np.arange(N0)) for v in x["NP"]], np.arange(N0), np.arange(N0, N))
    steps = {"431": lambda t: [v[N1:] for v in few.change("trip", t)], "492": lambda t: [v[N:] for v in old.change("trip", t)]}
    b, a = all_(new("NN")), all_(new("NP"))
    d = lambda q: f"usual {f(q[0] - b[0])} | other: old settings {f(q[1] - b[1])} | new settings {f(q[2] - b[2])}"
    lines = [f"== {family} {scanners}: N+N' {goal:.3f}; N+N' reads: usual {f(b[0])}, other old {f(b[1])}, new {f(b[2])}", f"   as they are    {d(a)}"]
    for w, m in steps.items():
        at = [ag(new("NP"))]
        for q in T[1:]:
            if at[-1] >= goal: break
            at.append(ag(m(q)))
        q = curve(at, goal); lines.append(f"   step {w}: agreement {' '.join(f'{v:.3f}' for v in at)} needs {'none' if q is None else f'{q:.2f}'}")
        if q: lines.append(f"   same agreement {d(all_(m(q)))}")
    return "\n".join(lines + [f"   {time.time() - t0:.0f} s"])
if __name__ == "__main__":
    from joblib import Parallel, delayed
    todo = [(a, s) for s in ("same", "better", "moved", "more", "less", "swapped") for a in ("mild", "hard")]
    print("volumes:", WORLDS, flush=True)
    for s in Parallel(n_jobs=int(sys.argv[1]), return_as="generator_unordered")(delayed(go)(*k) for k in todo): print(s, flush=True)
