"""Stage 431, second scoring, on made-up numbers: the corrected straight line against scikit-learn's RidgeCV (one study), and against penalties chosen on people kept apart (four studies).   python test_second.py"""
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
        kern.own, kern.kernels = M.own_share(p, fit), {1.0: (np.zeros(n), np.zeros((n, n)), np.zeros((200, n)))}  # no curved step
        new, _, first = M.two_steps(kern, t[fit], M.WIDE)
        r2 = lambda q: 1 - ((t[out] - q) ** 2).sum() / (t[out] ** 2).sum()
        theirs = RidgeCV(alphas=M.WIDE, alpha_per_target=True).fit(z[fit], t[fit])
        said = f"{groups} studies, {n} people, {wide} numbers: corrected {r2(new):+.3f}, scikit-learn {r2(theirs.predict(z[out])):+.3f}; at the smallest penalty {np.isclose(first, M.WIDE[0]).mean():.2f}, {np.isclose(theirs.alpha_, M.WIDE[0]).mean():.2f}"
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
print("ALL TESTS PASS")
