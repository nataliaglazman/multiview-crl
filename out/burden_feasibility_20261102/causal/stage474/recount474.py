"""Stage 474, the main numbers counted again. Shares no code with align474.py or answer474.py: straight lines solved with plain matrix
equations, trips as powers of the there-and-back matrix, agreement by a ridge on the code itself, and ANOTHER reader (a straight line only)
instead of the paper's. Written before any result of the stage was opened.   python recount474.py"""
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eig, solve

O, HERE = Path("/data/natalia/stage474"), Path(__file__).resolve().parent
LAM, SEEDS = 10.0 ** np.linspace(-4, 2, 25), (42, 1, 2)


def people():
    import sys

    sys.path.insert(0, str(HERE.parent / "stage471"))
    import look471 as L
    import read420 as A

    p = L.people()
    groups, gw = A.P.groups_of()
    return p, gw[:253][:, groups.index(A.MAIN)]


def alike(x, rows):
    x = np.asarray(x, np.float64)
    return (x - x[rows].mean(0)) / x[rows].std(0)


def ridge(x, y, fit, out):
    """Straight line with its own penalty for each column of y, the one that guesses each left-out person of the fit best."""
    m, t = x[fit].mean(0), y[fit].mean(0)
    u, s, vt = np.linalg.svd(x[fit] - m, full_matrices=False)
    uy, best, pred = u.T @ (y[fit] - t), np.full(y.shape[1], np.inf), np.empty((len(out), y.shape[1]))
    for lam in s[0] ** 2 * 10.0 ** np.linspace(-7, 1, 25):
        q = s**2 / (s**2 + lam)
        hat = 1 / len(fit) + (u**2 * q).sum(1)
        loo = ((((y[fit] - t) - u @ (q[:, None] * uy)) / (1 - hat)[:, None]) ** 2).sum(0)
        on = loo < best
        best[on] = loo[on]
        pred[:, on] = t[on] + (x[out] - m) @ (vt.T @ ((s / (s**2 + lam))[:, None] * uy[:, on]))
    return pred


def lines(a, b, train, ask):
    """W with b about a W, fitted on the training people, its penalty chosen on the people in ask."""
    x, y = a[train] - a[train].mean(0), b[train] - b[train].mean(0)
    s, c, best = x.T @ x / len(x), x.T @ y / len(x), (np.inf,)
    for lam in LAM:
        w = solve(s + lam * np.eye(len(s)), c, assume_a="pos")
        miss = (((b[ask] - b[ask].mean(0)) - (a[ask] - a[ask].mean(0)) @ w) ** 2).sum()
        if miss < best[0]:
            best = (miss, w, lam)
    return best[1], best[2]


def trips(there_back, t):
    if t == 1:
        return there_back
    e, v = eig(there_back)
    e = np.where(e.real > 1e-14, e.real, 0)
    return np.real(v * e**t @ np.linalg.inv(v))


def main():
    p, gw = people()
    train, new, y = np.flatnonzero(~p.held), np.flatnonzero(p.held), (p.y - p.y.mean(0)) / p.y.std(0)
    out = {}
    for kind, much in (("one", (0,)), ("cross", (0, .25, .5, 1, 2)), ("big", (0, .25, .5, 1, 2)), ("small", (0, 1))):
        for s in SEEDS:
            z = [alike(c, train) for c in np.load(O / f"local/{kind}_{s}.npz")["clean"]]
            miss, spread, wrong = {t: np.zeros(2) for t in much}, {t: np.zeros(2) for t in much}, {t: np.zeros(y.shape[1]) for t in much}
            for f, held in p.folds:
                a, b = np.intersect1d(new, f), np.intersect1d(new, held)
                if len(much) > 1:
                    (w0, _), (w1, _) = lines(z[0], z[1], train, a), lines(z[1], z[0], train, a)
                for t in much:
                    c = z if t == 0 else [z[0] @ trips(w0 @ w1, t), z[1] @ trips(w1 @ w0, t)]
                    q = [alike(x, a) for x in c]
                    for v in range(2):
                        g = ridge(q[1 - v], q[v], a, b)
                        miss[t][v] += ((q[v][b] - g) ** 2).sum()
                        spread[t][v] += (q[v][b] ** 2).sum()  # around the fitted people's mean, as in the first program
                    r = np.hstack([alike(x, f) for x in c])
                    wrong[t] += ((y[b] - ridge(r, y, f, b)) ** 2).sum(0)
            total = ((y[new] - y[new].mean(0)) ** 2).sum(0)
            for t in much:
                out[f"{kind}|{t}|{s}"] = [float(np.mean(1 - miss[t] / spread[t])), float((1 - wrong[t] / total) @ gw)]
            print(kind, s, {t: np.round(out[f"{kind}|{t}|{s}"], 4).tolist() for t in much}, flush=True)
    target = np.mean([out[f"one|0|{s}"][0] for s in SEEDS])
    usual = [out[f"one|0|{s}"][1] for s in SEEDS]
    for kind in ("big", "cross"):
        at = []
        for s in SEEDS:
            a, r = np.array([out[f"{kind}|{t}|{s}"] for t in (0, .25, .5, 1, 2)]).T
            at.append(float(np.interp(target, a, r)) if a.max() >= target and (np.diff(a) > 0).all() else float("nan"))
        out[f"{kind} at the usual network's agreement, a straight-line reader"] = at
        print(f"{kind}: at the usual agreement ({target:.3f}) a straight-line reader gets {np.round(at, 4).tolist()}; untouched {[round(out[f'{kind}|0|{s}'][1], 4) for s in SEEDS]}; usual network {np.round(usual, 4).tolist()}")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/recount.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
