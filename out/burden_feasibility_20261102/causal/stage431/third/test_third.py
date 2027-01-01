"""Stage 431, third scoring, on made-up numbers: the corrected straight line against scikit-learn's RidgeCV (one study), and against penalties chosen on people kept apart (four studies).   python test_third.py"""
from types import SimpleNamespace

import numpy as np
import read384 as Q
import score260
from sklearn.linear_model import RidgeCV

import score431 as M

r = np.random.default_rng(0)
for n, wide in ((646, 1024), (1083, 1024), (400, 5000)):
    for groups in (1, 4):
        study = np.sort(r.choice(4, n + 200, p=[.5, .26, .17, .07])) if groups == 4 else np.zeros(n + 200, int)
        order = r.permutation(n + 200)
        fit, out = np.sort(order[:n]), np.sort(order[n:])
        p = SimpleNamespace(study=study, where=np.eye(groups)[study])
        s = r.normal(size=(n + 200, 60)) * np.logspace(0, -1, 60)
        x = s @ r.normal(size=(60, wide)) + 2 * r.normal(size=(n + 200, wide)) + 5 * r.normal(size=(groups, wide))[study]
        y = s[:, :20] @ r.normal(size=(20, 15)) / 4 + r.normal(size=(n + 200, 15))
        z, t = M.S.without(p.where, x, fit), M.S.without(p.where, y, fit)
        z, t = z / z[fit].std(0), t / t[fit].std(0)
        k = z @ z.T
        kern = Q.kernel_of(k, wide, fit, out, score260.GRIDS["wide"])
        M.ready(kern, p, fit, 0)
        kern.kernels = {1.0: (np.zeros(n), np.zeros((n, n)), np.zeros((200, n)))}  # no curved step
        new, _, first = M.two_steps(kern, t[fit], M.WIDE)
        assert kern.low > 0, kern.low
        kern.way = "kept apart"
        apart_too = M.two_steps(kern, t[fit], M.WIDE)[0]
        r2 = lambda q: 1 - ((t[out] - q) ** 2).sum() / (t[out] ** 2).sum()
        theirs = RidgeCV(alphas=M.WIDE, alpha_per_target=True).fit(z[fit], t[fit])
        said = f"{groups} studies, {n} people, {wide} numbers: corrected {r2(new):+.3f}, scikit-learn {r2(theirs.predict(z[out])):+.3f}; at the smallest penalty {np.isclose(first, M.WIDE[0]).mean():.2f}, {np.isclose(theirs.alpha_, M.WIDE[0]).mean():.2f}"
        assert abs(r2(apart_too) - r2(new)) < .01, (said, r2(apart_too))
        if groups == 1:
            far = np.abs(new - theirs.predict(z[out])).max()
            assert np.allclose(first, theirs.alpha_) and far < 1e-6, (said, far)
            said += f"; same penalties, predictions within {far:.0e}"
        else:
            # penalties chosen by really leaving parts of the people out, means learned again without them
            part, total = r.permutation(n) % 10, 0
            for j in range(10):
                a, b = fit[part != j], fit[part == j]
                za, ta = M.S.without(p.where, x, a) / x[fit].std(0), M.S.without(p.where, y, a)
                g = (za @ za.T) * (wide / np.diag(za @ za.T)[a].sum() * len(a))
                lam, u = np.linalg.eigh(g[np.ix_(a, a)])
                total = total + np.array([((ta[b] - g[np.ix_(b, a)] @ (u @ ((u.T @ ta[a]) / (np.maximum(lam, 0) + q)[:, None]))) ** 2).sum(0) for q in M.WIDE])
            apart = np.array(M.WIDE)[total.argmin(0)]
            lam, u = np.linalg.eigh(k[np.ix_(fit, fit)])
            q = k[np.ix_(out, fit)] @ (u @ ((u.T @ t[fit]) / (np.maximum(lam, 0)[:, None] + apart)))
            assert abs(r2(q) - r2(new)) < .01 and np.isclose(first, M.WIDE[0]).mean() < .1, (said, r2(q))
            said += f"; chosen on people kept apart {r2(q):+.3f}"
        print(said)

# far values, cut at 20 spreads: exchanged people must read about 0, and the study means must really be gone (the second version left a little of them)
n, wide = 1354, 16384
study = np.sort(r.choice(4, n, p=[.52, .26, .17, .05]))
p = SimpleNamespace(study=study, where=np.eye(4)[study])
h = r.normal(size=(n, 12))
y = h @ r.normal(size=(12, 30)) / np.sqrt(12) + .6 * r.normal(size=(n, 30)) + r.normal(size=(4, 30))[study]
x = (np.c_[h, r.normal(size=(n, 788))] * np.arange(1, 801) ** -.7) @ r.normal(size=(800, wide)) + .02 * r.normal(size=(n, wide)) + 3 * r.normal(size=(4, wide))[study]
at = r.choice(wide, wide // 20, replace=False)
x[:, at] *= .01
x[r.integers(0, n, len(at)), at] += 2 * r.random(len(at))
order, fold = np.arange(n), np.zeros(n, int)
for k in range(4):
    i = np.flatnonzero(study == k)
    order[i], fold[r.permutation(i)] = r.permutation(i), np.arange(len(i)) % 5
fit, out = np.flatnonzero(fold), np.flatnonzero(fold == 0)
t = M.S.without(p.where, y, fit)
t = t / t[fit].std(0)
for name, z in (("own numbers", x), ("exchanged people", x[order])):
    k, size, left = M.product(p, z, fit)
    kern = M.ready(Q.kernel_of(k, size, fit, out, score260.GRIDS["wide"]), p, fit, left)
    got = {}
    for kern.way in M.WAYS:
        new, _, first = M.two_steps(kern, t[fit], M.WIDE)
        got[kern.way] = 1 - ((t[out] - new) ** 2).sum() / (t[out] ** 2).sum()
        assert got[kern.way] > .5 if z is x else -.05 < got[kern.way] < .01, (name, got)
    assert left < 1e-9 and kern.low > 0, (left, kern.low)
    print(f"far values, {name}: {got}, smallest denominator {kern.low:.1e}, study means left {left:.0e}")
    # the second version's product, on which the check of the denominators must fail
    y_ = M.S.without(p.where, z, fit)
    y_ = Q.tidy(y_ / y_[fit].std(0))
    y_ = Q.tidy((y_ - y_[fit].mean(0)) / y_[fit].std(0))
    kern = M.ready(Q.kernel_of(y_ @ y_.T / 32, 512, fit, out, score260.GRIDS["wide"]), p, fit, 0)
    new = M.two_steps(kern, t[fit], M.WIDE)[0]
    assert kern.low < 0, kern.low
    kern.way = "kept apart"
    other = M.two_steps(kern, t[fit], M.WIDE)[0]
    r2 = lambda q: 1 - ((t[out] - q) ** 2).sum() / (t[out] ** 2).sum()
    print(f"    the second version: {r2(new):+.3f}, smallest denominator {kern.low:.1e} (caught); kept apart {r2(other):+.3f}")

# one whole study left out: codes of 2 x 512 numbers, read by both programs, both ways; also with people exchanged inside their study
import ast
from pathlib import Path

tree = ast.parse(Path(__file__).with_name("recount431.py").read_text())
R = {"np": np, "study": study, "lowest": [np.inf], "groups": [np.flatnonzero(study == s) for s in np.unique(study)]}
exec(compile(ast.Module([x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in ("errors", "finite", "apart", "guess", "centred")], []), "recount431.py", "exec"), R)
code = np.stack([h @ r.normal(size=(12, 512)) + 1.5 * r.normal(size=(n, 512)) + 3 * r.normal(size=(4, 512))[study] for _ in range(2)])
every, grid = np.arange(n), score260.GRIDS["wide"]["ridge"]
for name, c in (("own numbers", code), ("exchanged people", code[:, order])):
    for s in range(4):
        fit, out = np.flatnonzero(study != s), np.flatnonzero(study == s)
        ((_, _, kern),) = M.S.kernels(p, c, [(fit, out)])
        t = M.S.without(p.where, M.S.without(p.where, y, fit), every)
        t = t / t[fit].std(0)
        M.ready(kern, p, fit, 0)
        z = [R["centred"](x, every) for x in c]
        z = [x / x[fit].std(0) for x in z]
        gram, got = sum(x @ x.T for x in z), {}
        for way, theirs in (("left out", "left out"), ("kept apart", "apart")):
            kern.way = way
            pred, R["lowest"][0] = M.two_steps(kern, t[fit], grid)[0], np.inf
            again = R["guess"](gram, 1024, fit, out, t[fit], grid, theirs)
            assert np.isfinite(pred).all() and np.abs(pred - again).max() < 1e-6, (name, s, way, np.abs(pred - again).max())
            got[way] = 1 - ((t[out] - pred) ** 2).sum() / (t[out] ** 2).sum()
            assert way == "kept apart" or R["lowest"][0] > 0
        assert kern.low > 0 and abs(got["left out"] - got["kept apart"]) < .015 and (got["left out"] > .3 if c is code else -.05 < min(got.values()) and max(got.values()) < .01), (name, s, got)
        print(f"study {s} left out, {len(fit)} fit, {name}: {got}, smallest denominator {kern.low:.1e}; the second program the same")
# a NaN must stop a reading
kern.way, kern.where = "kept apart", kern.where * np.nan
try:
    del kern.parts
    M.two_steps(kern, t[fit], grid)
    raise AssertionError("a NaN went through")
except (RuntimeError, np.linalg.LinAlgError) as e:
    print("a NaN stops the reading:", str(e)[:60])
print("ALL TESTS PASS")
