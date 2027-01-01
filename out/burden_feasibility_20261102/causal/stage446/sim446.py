"""Stage 446, arm 1 (rules: RULES_sim.md): simulated brains with a known graph of seven factors. Saved codes, simulated people only.

  python sim446.py OUT.json [--jobs 8]
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import norm, t as T

from across446 import across

CODES = Path(__file__).resolve().parents[1] / "stage385/codes"
KINDS = {"contrastive": [f"contrastive_s{s}" for s in range(66, 76)], "autoencoder with shifts": [f"AE-shift_s{s}" for s in range(66, 71)], "older autoencoder": [f"old_autoencoder_s{s}" for s in range(66, 76)]}
MAIN = KINDS["contrastive"] + KINDS["autoencoder with shifts"]
SPLITS, SIZES = 10, (500, 311, 177)
ALPHAS = np.r_[np.logspace(-30, -3, 55), np.linspace(.002, .6, 60), .05]
PLAIN = ("one scan, T1", "one scan, FLAIR", "average of both", "both codes, one reader")
WAYS = (*PLAIN, "across scans", "across scans, T1's reader for both", "true factors")
PAIRS = list(combinations(range(7), 2))
SETS = [[s for d in range(6) for s in combinations([k for k in range(7) if k not in p], d)] for p in PAIRS]


def reader(x, y, new, folds):
    """Kernel ridge on standardised numbers, one penalty a factor, chosen by five folds among the people it learns from. Returns the readings of each set of codes in `new`."""
    m, s = x.mean(0), x.std(0) + 1e-9
    x = (x - m) / s
    d = lambda a, b: ((a[:, None] - b[None]) ** 2).sum(2)  # noqa: E731
    dd = d(x, x)
    width, mean = np.median(dd[dd > 0]), y.mean(0)
    K, grid, err = np.exp(-dd / width), np.logspace(-3, 2, 11), np.zeros((11, y.shape[1]))
    for f in range(5):
        a, b = folds != f, folds == f
        w, v = np.linalg.eigh(K[np.ix_(a, a)])
        q, ya = v.T @ (y[a] - y[a].mean(0)), y[a].mean(0)
        kb = K[np.ix_(b, a)] @ v
        for i, g in enumerate(grid):
            err[i] += ((y[b] - ya - kb @ (q / (w + g)[:, None])) ** 2).sum(0)
    w, v = np.linalg.eigh(K)
    pick = grid[err.argmin(0)]
    beta = v @ ((v.T @ (y - mean)) / (w[:, None] + pick))
    return [mean + np.exp(-d((z - m) / s, x) / width) @ beta for z in new]


def plain(x):
    """p of every pair beside every set of the others: partial correlation, Fisher's z."""
    n, C, out = len(x), np.corrcoef(x.T), []
    for (i, j), sets in zip(PAIRS, SETS):
        p = []
        for s in sets:
            P = np.linalg.inv(C[np.ix_((i, j, *s), (i, j, *s))])
            r = np.clip(-P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]), -1 + 1e-12, 1 - 1e-12)
            p.append(2 * norm.sf(abs(np.arctanh(r)) * np.sqrt(n - len(s) - 3)))
        out.append(p)
    return np.array(out)


def two_scans(a, b):
    C, n = np.cov(np.column_stack([a, b]).T), len(a)
    node = [([k], [7 + k]) for k in range(7)]
    return np.array([[across(C, n, node[i], node[j], [node[k] for k in s]) for s in sets] for (i, j), sets in zip(PAIRS, SETS)])


BITS = [np.array([sum(1 << k for k in s) for s in sets]) for sets in SETS]
LEN = np.array([len(s) for s in SETS[0]])


def pc(p, alpha):
    near = ~np.eye(7, dtype=bool)
    for d in range(6):
        then = (near * (1 << np.arange(7))).sum(1)
        for q, (i, j) in enumerate(PAIRS):
            if near[i, j]:
                for side in (then[i], then[j]):
                    ok = (LEN == d) & ((BITS[q] & ~side) == 0)
                    if (p[q][ok] > alpha).any():
                        near[i, j] = near[j, i] = False
    return np.array([near[i, j] for i, j in PAIRS])


def one(name):
    with np.load(CODES / f"{name}.npz") as d:
        z, adj, x1, x2 = d["z_content"].astype(float), d["causal_adj"] != 0, d["emb_view1"].astype(float), d["emb_view2"].astype(float)
    true = np.array([(adj | adj.T)[i, j] for i, j in PAIRS])
    found, r2 = np.zeros((len(SIZES), len(WAYS), len(ALPHAS), SPLITS * 2, 21), bool), []
    for s in range(SPLITS):
        order = np.random.default_rng([446, 9, s]).permutation(len(z))
        for h, (fit, use) in enumerate(((order[:500], order[500:]), (order[500:], order[:500]))):
            folds = np.arange(500) % 5
            r1, own1 = reader(x1[fit], z[fit], [x1[use], x2[use]], folds)
            r22, = reader(x2[fit], z[fit], [x2[use]], folds)
            both, = reader(np.column_stack([x1, x2])[fit], z[fit], [np.column_stack([x1, x2])[use]], folds)
            sd = lambda v: (v - v.mean(0)) / v.std(0)  # noqa: E731
            t = z[use]
            c = lambda a, b: np.array([np.corrcoef(a[:, k], b[:, k])[0, 1] for k in range(7)])  # noqa: E731
            r2.append([c(r1, t), c(r22, t), c(r1, r22), c(both, t)])
            for i, n in enumerate(SIZES):  # the halves are in random order already
                w = slice(0, n)
                ps = [plain(r1[w]), plain(r22[w]), plain((sd(r1[w]) + sd(r22[w])) / 2), plain(both[w]), two_scans(r1[w], r22[w]), two_scans(r1[w], own1[w]), plain(t[w])]
                for j, p in enumerate(ps):
                    for a, alpha in enumerate(ALPHAS):
                        found[i, j, a, 2 * s + h] = pc(p, alpha)
    return name, found, true, np.array(r2)


def at_same(hits, false, want):
    """hits, false: by cutoff (rising). The false links where the true links found first reach `want` (straight line between cutoffs); None if they never do."""
    order = np.argsort(ALPHAS[:-1])
    h, f = np.maximum.accumulate(hits[order]), false[order]
    if h[-1] < want:
        return None
    i = int(np.argmax(h >= want))
    if i == 0 or h[i] == h[i - 1]:
        return float(f[i])
    q = (want - h[i - 1]) / (h[i] - h[i - 1])
    return float(f[i - 1] + q * (f[i] - f[i - 1]))


def gap(v):
    v = np.array(v, float)
    m, half = v.mean(), T.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return {"mean": round(m, 3), "low": round(m - half, 3), "high": round(m + half, 3), "networks": len(v)}


def main():
    q = argparse.ArgumentParser()
    q.add_argument("out", type=Path)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    got = {n: r for n, *r in Parallel(n_jobs=a.jobs)(delayed(one)(n) for k in KINDS.values() for n in k)}
    true = got[MAIN[0]][1]
    out = {"people": "1,000 simulated people of stage 385, readers fitted on one half, graphs drawn on the other, ten splits, both ways", "true links": int(true.sum()), "pairs without a link": int((~true).sum()), "cutoff .05": {}, "same share of true links": {}, "R1": {}, "readings": {}}
    hit = {n: r[0][..., true].sum(-1).mean(-1) for n, r in got.items()}  # sizes x ways x cutoffs
    bad = {n: r[0][..., ~true].sum(-1).mean(-1) for n, r in got.items()}
    pcs = {n: (r[0] & ~r[0][:, [WAYS.index("true factors")]][:, :, [-1]]).sum(-1).mean(-1) for n, r in got.items()}
    for i, size in enumerate(SIZES):
        out["cutoff .05"][size] = {k: {w: {"true links found": round(float(np.mean([hit[n][i, j, -1] for n in ns])), 2), "false links": round(float(np.mean([bad[n][i, j, -1] for n in ns])), 2), "links that PC on the true factors does not draw": round(float(np.mean([pcs[n][i, j, -1] for n in ns])), 2)} for j, w in enumerate(WAYS)} for k, ns in KINDS.items()}
        r, me = {}, WAYS.index("across scans")
        for k, ns in {**KINDS, "contrastive and autoencoder with shifts": MAIN}.items():
            r[k] = {}
            for w in ("one scan", "average of both", "both codes, one reader"):
                js = [WAYS.index(x) for x in ([w] if w in WAYS else PLAIN[:2])]
                per = [[at_same(hit[n][i, j], bad[n][i, j], hit[n][i, me, -1]) for j in js] for n in ns]
                ok = [m for m, p in enumerate(per) if None not in p]
                other, mine = [np.mean(per[m]) for m in ok], [bad[ns[m]][i, me, -1] for m in ok]
                r[k][w] = {"its false links": round(float(np.mean(other)), 3), "across scans": round(float(np.mean(mine)), 3), "difference": gap(np.array(mine) - other), "networks where it never finds as many": len(ns) - len(ok)} if len(ok) > 1 else None
        out["same share of true links"][size] = r
    m = out["same share of true links"][500]
    truth = np.mean([bad[n][0, -1, -1] for n in MAIN])
    for k, ns in {**KINDS, "contrastive and autoencoder with shifts": MAIN}.items():
        one_scan = np.mean([bad[n][0, :2, -1].mean() for n in ns])
        halves = all(m[k][w] and m[k][w]["across scans"] <= m[k][w]["its false links"] / 2 and m[k][w]["difference"]["high"] < 0 for w in ("one scan", "average of both"))
        out["R1"][k] = "NOTHING TO FIX" if one_scan - truth < .5 else "PASS" if halves else "FAIL"
    names = ["r, T1 reading", "r, FLAIR reading", "r between the readings", "r, both codes"]
    out["readings"] = {k: {**{w: np.mean([got[n][2][:, i] for n in ns], (0, 1)).round(3).tolist() for i, w in enumerate(names)}} for k, ns in KINDS.items()}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({"R1": out["R1"], "PC on true factors, false links": round(float(truth), 2)}))


if __name__ == "__main__":
    main()
