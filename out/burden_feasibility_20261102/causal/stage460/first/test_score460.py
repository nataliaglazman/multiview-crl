"""Stage 460: the words, the reader against scikit-learn and against stage 431's reader, far values, exchanged people, NaN. No real data.   python test_score460.py"""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import score260
from sklearn.linear_model import RidgeCV

import score425 as S
import score431 as M
import score460 as C

# 1. the words, by both programs
tree = ast.parse(Path(__file__).with_name("recount460.py").read_text())
R = {"np": np, "N": C.N, "S": S, "lowest": [np.inf]}
exec(compile(ast.Module([x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in ("verdict", "errors", "finite", "apart", "guess", "centred")], []), "recount460.py", "exec"), R)
A = "THE AUTOENCODER IS AHEAD: "
for v, pairs, want in (([.02, .01, .03], (.02, .01, .03), "LEAD"), ([.015, .001, .03], (.02, .005, .02), "LEAD"), ([.0149, .001, .03], (.02, .005, .02), "SMALL LEAD"), ([.02, .01, .03], (.05, -.001, .02), "CAN'T TELL"),
                       ([.02, -.001, .04], (.02, .01, .03), "CAN'T TELL"), ([.002, -.014, .0149], (.02, -.01, 0), "LEVEL"), ([.002, -.0151, .01], (.02, -.01, 0), "CAN'T TELL"), ([.005, -.001, .0151], (.01, .01, .01), "CAN'T TELL"),
                       ([.005, .001, .009], (.02, 0, .001), "CAN'T TELL"), ([-.02, -.03, -.01], (-.02, -.01, -.03), A + "LEAD"), ([-.005, -.009, -.001], (-.01, -.001, -.004), A + "SMALL LEAD"), ([-.02, -.03, -.01], (-.05, .001, -.01), "CAN'T TELL"),
                       ([0, -.01, .01], (.01, -.01, 0), "LEVEL")):
    assert C.word(v, pairs) == R["verdict"](*v, pairs) == want, (v, pairs, C.word(v, pairs), want)
print("PASS 1: the words, both programs, 13 cases at and around the lines")

# 2. the reader
r, n = np.random.default_rng(0), 1354
study = np.sort(r.choice(4, n, p=[.52, .26, .17, .05]))
p = SimpleNamespace(study=study, where=np.eye(4)[study])
R["study"], R["groups"] = study, [np.flatnonzero(study == s) for s in range(4)]
h = r.normal(size=(n, 12))
y = h @ r.normal(size=(12, 30)) / np.sqrt(12) + .6 * r.normal(size=(n, 30)) + r.normal(size=(4, 30))[study]
x = np.stack([h @ r.normal(size=(12, 512)) + 1.5 * r.normal(size=(n, 512)) + 9 * r.normal(size=(4, 512))[study] for _ in range(2)])
for v in (0, 1):  # far values: in 50 numbers one person each is 20 to 40 spreads away
    at = r.choice(512, 50, replace=False)
    x[v, r.integers(0, n, 50), at] += r.choice((-1, 1), 50) * r.uniform(20, 40, 50) * x[v][:, at].std(0)
order, fold = np.arange(n), np.zeros(n, int)
for k in range(4):
    i = np.flatnonzero(study == k)
    order[i], fold[r.permutation(i)] = r.permutation(i), np.arange(len(i)) % 5
p.folds = [(np.flatnonzero(fold != 0), np.flatnonzero(fold == 0))]
parts, grid = [(np.flatnonzero(study != k), np.flatnonzero(study == k)) for k in range(4)], score260.GRIDS["wide"]["ridge"]
r2 = lambda t, q: 1 - ((t - q) ** 2).sum() / (t**2).sum()
for name, c in (("own codes", x), ("exchanged people", x[:, order])):
    for label, cut in (("five folds", None), ("a study left out", parts)):
        for views in ((0, 1), (1,)):
            for (fit, out, kern), (_, _, first) in zip(C.kernels(p, c, views, parts=cut), S.kernels(p, c, cut) if len(views) == 2 else M.kernels(p, c, views) if cut is None else C.kernels(p, c, views, parts=cut)):
                assert kern.left < 1e-9
                k1, k2 = (z.design_train[:, 1:] @ z.design_train[:, 1:].T for z in (kern, first))
                assert np.abs(k1 - k2).max() < 1e-7 * np.abs(k1).max(), "other products than stages 425 and 431"
                t = S.without(p.where, y, fit if cut is None else np.arange(n))
                t = t / t[fit].std(0)
                z = [R["centred"](c[v], fit if cut is None else np.arange(n)) for v in views]
                gram, got = sum((q / q[fit].std(0)) @ (q / q[fit].std(0)).T for q in z), {}
                for way, theirs in (("left out", "left out"), ("kept apart", "apart")):
                    kern.way, R["lowest"][0] = way, np.inf
                    pred = M.two_steps(kern, t[fit], grid)[0]
                    again = R["guess"](gram, 512 * len(views), fit, out, t[fit], grid, (theirs,))[theirs]
                    assert np.isfinite(pred).all() and np.abs(pred - again).max() < 1e-6, (name, label, way, np.abs(pred - again).max())
                    got[way] = r2(t[out], pred)
                assert kern.low > 0 and abs(got["left out"] - got["kept apart"]) < .015 and (got["left out"] > .3 if name == "own codes" else -.05 < min(got.values()) and max(got.values()) < .01), (name, label, views, got)
            print(f"PASS 2: {name}, {label}, {len(views)} scan(s): left out {got['left out']:+.3f}, kept apart {got['kept apart']:+.3f}, smallest denominator {kern.low:.1e}; the second program the same")
one = SimpleNamespace(study=np.zeros(n, int), where=np.ones((n, 1)), folds=p.folds)
((fit, out, kern),) = C.kernels(one, x)
t = S.without(one.where, y, fit)
kern.kernels = {1.0: (np.zeros(len(fit)), np.zeros((len(fit),) * 2), np.zeros((len(out), len(fit))))}  # no curved step
z = np.hstack([S.without(one.where, v, fit) / v[fit].std(0) for v in x])
theirs = RidgeCV(alphas=grid, alpha_per_target=True).fit(z[fit], t[fit])
new, _, first = M.two_steps(kern, t[fit], grid)
assert np.allclose(first, theirs.alpha_) and np.abs(new - theirs.predict(z[out])).max() < 1e-6
print("PASS 3: one study, the straight line alone is scikit-learn's, same penalties")
bad = x.copy()
bad[0, 3, 7] = np.nan
try:
    for fit, out, kern in C.kernels(p, bad):
        t = S.without(p.where, y, fit)
        M.two_steps(kern, t[fit], grid)
    raise AssertionError("a NaN went through")
except (RuntimeError, np.linalg.LinAlgError, ValueError) as e:
    print("PASS 4: a NaN stops the reading:", str(e)[:60])
print("ALL TESTS PASS")
