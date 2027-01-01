"""Stage 449, second program: really draws 2,000 studies in which each person is seen once. Own outcome, own ridge line, own directions; shares only the loader's people and the split into tenths with late_scan.py.
Prints how far kept and left are from the closed result, not the values.   python second449.py"""
import contextlib, io, json
from pathlib import Path

import numpy as np

import load449

STUDIES = 2000


def outcome(Y1, Y2):
    a, b = [], []
    mean, sd = [np.nanmean(Y1[:, j]) for j in range(5)], [np.nanstd(Y1[:, j]) for j in range(5)]
    for p, q in zip(Y1, Y2):
        have = [j for j in range(5) if p[j] == p[j] and q[j] == q[j]]
        good = len(have) >= 3
        a.append(np.mean([(p[j] - mean[j]) / sd[j] for j in have]) if good else np.nan)
        b.append(np.mean([(q[j] - mean[j]) / sd[j] for j in have]) if good else np.nan)
    a, b = np.array(a), np.array(b); k = a == a
    return k, (a[k] - a[k].mean()) / a[k].std(), (b[k] - a[k].mean()) / a[k].std()


def line(X, y, lam):
    """Ridge by the people-by-people form; returns a function."""
    m, c = X.mean(0), y.mean(); Z = X - m
    w = Z.T @ np.linalg.solve(Z @ Z.T + lam * np.eye(len(y)), y - c)
    return lambda Q: c + (Q - m) @ w


def tuned(X, y):
    part = np.random.default_rng(0).permutation(len(y)) % 10; lams = 10.0 ** np.linspace(0, 6, 25); loss = np.zeros(25)
    for f in range(10):
        o = part != f; m, c = X[o].mean(0), y[o].mean(); U, s, Vt = np.linalg.svd(X[o] - m, full_matrices=False); g = U.T @ (y[o] - c); P = (X[~o] - m) @ Vt.T
        loss += [((y[~o] - c - P @ (s * g / (s * s + l))) ** 2).sum() for l in lams]
    return line(X, y, lams[int(np.argmin(loss))])


def without(D, k):
    m = D.mean(0); q = [m / np.sqrt(m @ m)]; R = D - m; R = R - np.outer(R @ q[0], q[0])
    w, V = np.linalg.eigh(R.T @ R); q += [V[:, -1 - j] for j in range(k - 1)]
    Q = np.linalg.qr(np.array(q).T)[0]; return np.eye(len(m)) - Q @ Q.T


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()):
        d = load449.build()
    k, y1, y2 = outcome(d["Y1"], d["Y2"]); F1, F2 = d["F1"][k], d["F2"][k]; n = len(y1)
    tenth = np.random.default_rng(0).permutation(n) % 10; M = {a: np.empty((2, n)) for a in ("as it is", "4 out")}
    for f in range(10):
        o, t = tenth != f, tenth == f; m, s = F1[o].mean(0), F1[o].std(0); A, B = (F1 - m) / s, (F2 - m) / s
        for a, P in (("as it is", np.eye(F1.shape[1])), ("4 out", without((B - A)[o], 4))):
            r = tuned(A[o] @ P, y1[o]); M[a][0, t], M[a][1, t] = r(A[t] @ P), r(B[t] @ P)
    S = M["as it is"][0]; p = .1 + .8 / (1 + np.exp(-2 * (S - S.mean()) / S.std()))
    g = np.random.default_rng(449); real, still = {a: [] for a in ("raw", *M)}, {a: [] for a in ("raw", *M)}
    for _ in range(STUDIES):
        late = g.random(n) < p
        for a in real:
            m1, m2 = M[a] if a in M else (0 * y1, 0 * y2)
            real[a].append((y2 - m2)[late].mean() - (y1 - m1)[~late].mean())   # late people seen at their second visit
            still[a].append((y1 - m1)[late].mean() - (y1 - m1)[~late].mean())  # the same study if no time had passed
    real, still = ({a: np.mean(v) for a, v in q.items()} for q in (real, still)); truth = real["raw"] - still["raw"]
    first = json.load(open(Path(load449.H) / "closed/points.json")); worst = 0
    for a in M:
        gaps = abs((real[a] - still[a]) / truth - first[a][1]), abs(still[a] / still["raw"] - first[a][2]); worst = max(worst, *gaps)
        print(f"{a}: kept differs by {gaps[0]:.4f}, left by {gaps[1]:.4f}")
    print("SECOND PROGRAM AGREES" if worst <= .02 else "SECOND PROGRAM DISAGREES")
