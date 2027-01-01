"""Stage 397: the two main gaps again, written apart from pair397.py (it imports nothing of it). From the saved components, people and own parts it learns the matching maps by another
route (generalised eigenvalues), reads by plain least squares with a penalty, redraws people one by one, and compares.
    python recount397.py RESULT.json PARTS          exit 1 if a gap or an interval end differs by more than .003, or a word differs"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve

result, folder = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
if sorted(f.stem for f in folder.glob("g*.npz")) != sorted(result["regions"]) or len(result["regions"]) != 6:
    sys.exit("RECOUNT FAILED: regions missing")
lam = [10 ** (-1 + 0.5 * i) for i in range(15)]


def matched(x, y, ridge, k=32):
    x, y = np.asarray(x) - np.mean(x, 0), np.asarray(y) - np.mean(y, 0)
    cxx, cyy, cxy = x.T @ x / len(x), y.T @ y / len(y), x.T @ y / len(x)
    cxx[np.diag_indices(len(cxx))] += ridge * np.mean(np.diag(cxx))
    cyy[np.diag_indices(len(cyy))] += ridge * np.mean(np.diag(cyy))
    w, a = eigh(cxy @ solve(cyy, cxy.T, assume_a="pos"), cxx)
    a = a[:, np.argsort(-w)[:k]]
    return a, solve(cyy, cxy.T @ a, assume_a="pos")


def fitted(x, y, z, p):
    m, s = x.mean(0), x.std(0)
    x, z = (x - m) / s, (z - m) / s
    return y.mean() + z @ solve(x.T @ x + p * np.eye(x.shape[1]), x.T @ (y - y.mean()), assume_a="pos")


err, tot = {1: [], 2: [], 3: []}, []
for g in result["regions"]:
    d = np.load(folder / f"{g}.npz")
    k = lambda name: d["keep~" + name]  # noqa: E731
    base = {(v, s): k(f"base_{v}_{s}").astype(np.float64) for v in ("t1", "flair") for s in (0, 1)}
    train, fit, new, own, side = k("train"), k("fit"), k("new"), k("own"), k("side")
    parts, at = [], 0
    for size in k("sizes"):
        parts.append(k("parts")[at : at + size])
        at += size
    t = lambda v, s: base[v, s][train]  # noqa: E731
    left = np.vstack([t("t1", 0), t("t1", 1)])
    ways = {1: (np.eye(256)[:, :32], np.eye(256)[:, :32]), 2: matched(left, np.vstack([t("flair", 0), t("flair", 1)]), float(k("ridge2"))),
            3: matched(left, np.vstack([t("flair", 1), t("flair", 0)]), float(k("ridge3")))}
    y = own[len(fit) :]
    tot.append(y)
    for m, (a, b) in ways.items():
        e = np.zeros_like(y)
        for j in range(y.shape[1]):
            s = int(side[j])
            code = np.hstack([base["t1", s] @ a, base["flair", s] @ b])
            x, o = code[fit], own[: len(fit), j]
            miss = [sum(((fitted(np.delete(x, h, 0), np.delete(o, h), x[h], p) - o[h]) ** 2).sum() for h in parts) for p in lam]
            e[:, j] = fitted(x, o, code[new], lam[int(np.argmin(miss))]) - y[:, j]
        err[m].append(e)


def score(m, who):
    return np.mean([np.mean(1 - (e[who] ** 2).sum(0) / ((y[who] - y[who].mean(0)) ** 2).sum(0)) for e, y in zip(err[m], tot)])


n, rng, bad = len(tot[0]), np.random.default_rng(1), False
draws = [rng.integers(0, n, n) for _ in range(2000)]
s = {m: np.array([score(m, w) for w in draws]) for m in err}
for q, a, b in (("A", 3, 2), ("B", 3, 1)):
    gap, (low, high) = score(a, np.arange(n)) - score(b, np.arange(n)), np.percentile(s[a] - s[b], [2.5, 97.5])
    word = "yes" if gap >= 0.02 and low > 0 else "no" if high < 0.02 else "cannot tell"
    was, said = result["gaps"][f"{q}|32"], result["words"][q]
    ok = max(abs(gap - was[0]), abs(low - was[1]), abs(high - was[2])) <= 0.003 and said in (word, "the test can't answer")
    bad |= not ok
    print(f"RECOUNT {q}: {gap:+.4f} [{low:+.4f}, {high:+.4f}] {word}; the program said {was[0]:+.4f} [{was[1]:+.4f}, {was[2]:+.4f}] {said}: {'agrees' if ok else 'DIFFERS'}")
sys.exit(1 if bad else 0)
