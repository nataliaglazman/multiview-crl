"""A more faithful made-up world: what the volumes need is well shared, the rest of a code is junk that T1 and FLAIR share more or less. Quick look at ADNI's side: 710 training people and 272 new ones, as stage 492 part A."""
import sys, time
import numpy as np
import align474 as M, score492 as X, score431 as R, read384 as Q, score260, code_to_code as CC, score486 as E, reader as Z
from types import SimpleNamespace
T = (0, .1, .25, .5, 1, 2, 4); grid = score260.GRIDS["wide"]
def world(c, n, r, seeds=(42, 1)):
    fall = lambda q, p: np.arange(1, q + 1) ** -p / np.sqrt((np.arange(1, q + 1) ** (-2.0 * p)).sum())
    k = dict(A=c["ka"], B=c["kb"], O=c["ko"], J=c["kj"])
    rho = dict(A=np.linspace(*c["ra"], k["A"]), B=np.linspace(*c["rb"], k["B"]), O=np.zeros(k["O"]), J=r.permutation(np.linspace(*c["rj"], k["J"])))
    size = dict(A=fall(k["A"], c["pa"]), B=fall(k["B"], c["pb"]), O=fall(k["O"], .3), J=fall(k["J"], c["pj"]))
    sh = {g: r.standard_normal((n, k[g])) * np.sqrt(rho[g]) for g in k}; ow = {g: [r.standard_normal((n, k[g])) * np.sqrt(1 - rho[g]) for _ in range(2)] for g in k}
    def code(loud, noise, g, wide=512):
        load = {q: g.standard_normal((k[q], wide)) * size[q][:, None] * w for q, w in loud.items()}
        out = np.stack([sum((sh[q] + ow[q][v]) @ load[q] for q in loud) + noise * g.standard_normal((n, wide)) for v in range(2)])
        return out
    got = {}
    for s in seeds:
        got["N", s] = code(dict(A=1, J=c["jN"]), c["nN"], np.random.default_rng([1, s]))
        got["P", s] = code(dict(A=c["aP"], B=c["bP"], O=c["oP"], J=c["jP"]), c["nP"], np.random.default_rng([2, s]))
    unit = lambda x: x / x.std(0)
    mix = lambda x, g, p: x @ (g.standard_normal((x.shape[1], c.get("vol", 60))) * (np.arange(1, x.shape[1] + 1) ** -p)[:, None])
    g = np.random.default_rng(7)
    a, b, o = unit(mix(sh["A"], g, .3)), unit(mix(sh["B"], g, .1)), unit(mix(ow["O"][0], g, .1) + mix(ow["O"][1], g, .1))
    e = g.standard_normal((n, c.get("vol", 60)))
    y = np.hstack([a + c["cB"] * m + c["ny"] * e for m in (b, (b + o) / 2 ** .5, o, 0 * b)])
    return got, y
def heart(got, first, h):
    for q in got:
        mid = got[q][:, :first].mean(0); got[q][:, :first] += h * (mid - got[q][:, :first])
    return got
def joins(got, n0):
    lay = lambda s: (np.random.default_rng([493, s]).standard_normal((292, 512)) * np.geomspace(1, .1, 292)[:, None] / 512 ** .5, np.zeros(292))
    b = {}
    for (k, s), x in got.items():
        x = list(x) if k == "P" else E.answers([E.trainers(v, slice(0, n0)) for v in x], *lay(s))
        b[k, s] = X.block(x, n0, k == "N")
    return {"NN": X.joined(b["N", 42], b["N", 1]), "NP": X.joined(b["N", 42], b["P", 42]), "P": b["P", 42], "N": b["N", 42]}
def quick(z, fit, out):
    """agreement, all numbers alike"""
    r = []
    z = [M.scaled(v, fit) for v in z]
    for v in range(2):
        x, y = z[1 - v], z[v]; s, u = np.linalg.eigh(x[fit] @ x[fit].T); s = np.maximum(s, 0); uy, to = u.T @ y[fit], x[out] @ x[fit].T @ u; best = None
        for lam in s.max() * np.logspace(-7, 1, 25):
            h = s / (s + lam); e = (((y[fit] - u @ (h[:, None] * uy)) / (1 - 1 / len(fit) - u**2 @ h)[:, None]) ** 2).sum(0); g = to @ (uy / (s + lam)[:, None])
            if best is None: best = [e, g]
            else: on = e < best[0]; best[0][on] = e[on]; best[1][:, on] = g[:, on]
        r.append((((y[out] - best[1]) ** 2).sum(), (y[out] ** 2).sum()))
    return r
def adni(c, trips=T, read_at=(0, .5, 2, 4), folds=2, names=("NP", "NN")):
    n0, held = 710, 272; n = n0 + held; r = np.random.default_rng(1)
    got, y = world(c, n, r); x = joins(heart(got, n0, c["heart"]), n0); y = (y - y.mean(0)) / y.std(0)
    f = lambda l: " ".join(f"{v:.3f}" for v in l); lines = []
    parts = [(np.setdiff1d(np.arange(n), h), h) for h in CC.fold_list(n)]; new = np.arange(n0, n)
    for name in names:
        z = [M.scaled(v, np.arange(n0)) for v in x[name]]; miss, pr = {t: [] for t in trips}, {t: [np.full(y.shape, np.nan) for _ in range(4)] for t in read_at}
        for i, (fit, out) in enumerate(parts):
            st = M.Step(z, np.arange(n0), np.intersect1d(new, fit))
            for t in trips:
                w = st.change("trip", t) if t else z; miss[t].append(quick(w, np.intersect1d(new, fit), np.intersect1d(new, out)))
                if t in read_at and i < folds:
                    w = [M.scaled(v, fit) for v in w]; wide = w[0].shape[1]; k = [v @ v.T for v in w]; ho = np.intersect1d(new, out)
                    pr[t][0][ho] = score260.kprime_columns(Q.kernel_of(k[0] + k[1], 2 * wide, fit, ho, grid), y[fit], grid["ridge"])[0]
                    a = b = 0
                    for v in range(2):
                        u = w[v].copy(); u[ho] = w[1 - v][ho]
                        pr[t][1 + v][ho] = score260.kprime_columns(Q.kernel_of(u @ u.T, wide, fit, ho, grid), y[fit], grid["ridge"])[0]
        ag = [float(np.mean([1 - sum(m[v][0] for m in miss[t]) / sum(m[v][1] for m in miss[t]) for v in range(2)])) for t in trips]
        on = np.concatenate([np.intersect1d(new, o) for _, o in parts[:folds]])
        r2 = lambda g: (1 - ((y[on] - g[on]) ** 2).sum(0) / ((y[on] - y[on].mean(0)) ** 2).sum(0)).reshape(4, -1).mean(1)
        us, ot = [r2(pr[t][0]) for t in read_at], [(r2(pr[t][1]) + r2(pr[t][2])) / 2 for t in read_at]
        lines.append(f"  {name}: agreement {f(ag)}" + "".join(f"\n      {w}: at trips {read_at}: usual {f([u[i] for u in us])} | other {f([u[i] for u in ot])}" for i, w in enumerate(("shared", "mixed", "one", "nothing"))))
    if "P" not in names:
        al = {k: [quick(x[k], np.intersect1d(new, fit), np.intersect1d(new, out)) for fit, out in parts] for k in ("N", "P")}
        lines.insert(0, "  alone: " + " ".join(f"{k} {float(np.mean([1 - sum(m[v][0] for m in al[k]) / sum(m[v][1] for m in al[k]) for v in range(2)])):.3f}" for k in al))
    return "\n".join(lines)
BASE = dict(ka=50, kb=60, ko=40, kj=300, ra=(.98, .75), rb=(.95, .6), rj=(.9, 0.), pa=.7, pb=.3, pj=.2, jN=.55, nN=.1, aP=.6, bP=.6, oP=.35, jP=1., nP=.1, cB=.6, ny=1.4, heart=.6)
KNOWN = """known: N .641 P .378
  NP: agreement .483 .540 .583 .627 .681 .742 .801; usual (0, .5, 2, 4) .333 .327 .319 .311 | other .313 .311 .304 .299
  NN: agreement .644 .671 .696 .724 .758 .798 .839; usual .307 .292 .274 .260 | other .285 .276 -.044 -1.975"""
def go(k, c):
    t0 = time.time(); return f"== {k}\n{adni(BASE | c)}\n   {time.time() - t0:.0f} s"
if __name__ == "__main__":
    from joblib import Parallel, delayed
    C = {"base": {}, "less junk": dict(jN=.4, jP=.8), "junk .7-.1": dict(rj=(.7, .1)), "heart 0": dict(heart=0.)}
    print(KNOWN, flush=True)
    for s in Parallel(n_jobs=4, return_as="generator_unordered")(delayed(go)(k, c) for k, c in C.items()): print(s, flush=True)
