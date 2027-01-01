"""Stage 488, gate 5, part C: stage 434's second program (again434.py) with the one copy each of s, n and g, and the two networks they are compared with. Stage 434, the second program: the main numbers once more, without brain434's functions (plain least squares on the people's rows, own components, own PC, shuffles instead of F tables).

  python recount434.py O --adni A [--jobs J]      -> O/again.json (group numbers only)
"""
import argparse
import json
import os
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.stats import f as F
from scipy.stats import norm

q = argparse.ArgumentParser()
q.add_argument("o", type=Path)
q.add_argument("--adni", type=Path)
q.add_argument("--jobs", type=int, default=8)
a = q.parse_args()
O, TRAIN = a.o, int(os.environ.get("S434_ANY", 1121))
K = json.loads((O / "pilot.json").read_text())["chosen"]
P = dict(np.load(O / "local/people.npz"))
ORDER = ["amyloid", "ab42_40", "ptau217", "tau", "nfl"]
SETS = {"blood": ["ab42_40", "ptau217", "nfl"], "all": ["ab42_40", "ptau217", "nfl", "amyloid", "tau"]}
NAMES = ["s42", "n42", "g42", *(f"{k}{s}" for k in "ce" for s in (42, 1, 2))]  # one copy each of s, n and g


def score(v):
    order = np.empty(len(v))
    for i, x in enumerate(v):
        order[i] = (v < x).sum() + ((v == x).sum() + 1) / 2
    z = norm.ppf((order - .5) / len(v))
    return (z - z.mean()) / z.std()


def components(name, rows):
    """The K leading components by the eigenvectors of the correlations between the numbers, from the training people."""
    x = np.load(O / f"local/code_{name}.npy")
    z = (x - x[:TRAIN].mean(0)) / x[:TRAIN].std(0)
    _, v = np.linalg.eigh(np.nan_to_num(z[:TRAIN]).T @ np.nan_to_num(z[:TRAIN]))
    return np.nan_to_num(z[rows]) @ v[:, ::-1][:, :K]


def rss(y, x):
    return ((y - x @ np.linalg.lstsq(x, y, rcond=None)[0]) ** 2).sum(0)


def test(y, x, given):
    """One column y on the columns x beside `given`: p, and the share explained freed of chance."""
    small, big = rss(y, given), rss(y, np.column_stack([given, x]))
    left = len(y) - np.linalg.matrix_rank(given)
    d = left - x.shape[1]
    return F.sf((small - big) / x.shape[1] / (big / d), x.shape[1], d), 1 - big / d / (small / left)


def two(y, z, given):
    """Two columns z (age and its square) against one column y, or one against one."""
    return test(y[:, 0], z, given)[0] if y.shape[1] == 1 else test(z[:, 0], y, given)[0]


def graph(nodes, one):
    """Stable PC with the last-but-one node never adjusted for and nothing asked among the first three. The last node is the brain."""
    n, last, keep = len(nodes), len(nodes) - 2, {frozenset(p) for p in combinations(range(len(nodes)), 2)}

    def p_of(i, j, given):
        x = np.column_stack([one, *(nodes[k] for k in given)])
        if nodes[i].shape[1] > nodes[j].shape[1]:
            i, j = j, i
        if nodes[i].shape[1] == 1:
            return test(nodes[i][:, 0], nodes[j], x)[0]
        # age (two columns) against the brain: Wilks' lambda from the leftovers
        left = lambda y: y - x @ np.linalg.lstsq(x, y, rcond=None)[0]  # noqa: E731
        A, B = left(nodes[i]), left(nodes[j])
        C = A - B @ np.linalg.lstsq(B, A, rcond=None)[0]
        root = np.sqrt(np.linalg.det(C.T @ C) / np.linalg.det(A.T @ A))
        k, m = B.shape[1], len(x) - np.linalg.matrix_rank(x) - B.shape[1]
        return F.sf((1 - root) / root * (m - 1) / k, 2 * k, 2 * (m - 1))

    for size in range(n):
        near = {i: [j for j in range(n) if frozenset((i, j)) in keep] for i in range(n)}
        for i, j in [tuple(sorted(e)) for e in keep]:
            if j < 3:
                continue
            for side in (near[i], near[j]):
                may = [k for k in side if k not in (i, j, last)]
                if any(p_of(i, j, c) > .05 for c in combinations(may, size)):
                    keep.discard(frozenset((i, j)))
                    break
    return np.array([[frozenset((i, j)) in keep if i != j else False for j in range(n)] for i in range(n)])


def compare(g, name):
    at = [ORDER.index(m) for m in SETS[g]]
    use = np.flatnonzero(P["held"] & np.isfinite(P["cognition"]) & np.isfinite(P["far"][:, at]).all(1))
    x, n = components(name, P["rows"][use]), len(use)
    age, sex, apoe = P["z"][use, 0], P["z"][use, 1], P["z"][use, 2]
    t = (age - age.mean()) / age.std()
    nodes = [np.column_stack([t, t * t]), sex[:, None], apoe[:, None].astype(float), *(score(P["far"][use, j])[:, None] for j in at), score(P["cognition"][use])[:, None], x]
    one, saved = np.ones((n, 1)), dict(np.load(O / f"local/real_{g}_unseen_main_{name}.npz"))
    base, out, mine = np.column_stack([one, nodes[0], nodes[1]]), {"people": n == int(saved["n"])}, []
    some = range(2, len(nodes) - 1)
    for i in some:
        rest, best = [k for k in range(2, len(nodes) - 2) if k != i], 0
        for r in range(len(rest) + 1):
            for c in combinations(rest, r):
                p, share = test(nodes[i][:, 0], x, np.column_stack([base, *(nodes[k] for k in c)]))
                best = max(best, p)
                first = (p, share) if r == 0 else first
        mine.append([first[0], best, first[1], share])
    out["brain"] = float(np.abs(np.array(mine) - saved["brain"]).max())
    far = 0
    for line, (i, j) in zip(saved["pair"], combinations(some, 2)):
        rest, w = [k for k in range(2, len(nodes) - 2) if k not in (i, j)], [0, 0]
        for b in (0, 1):
            for r in range(len(rest) + 1):
                for c in combinations(rest, r):
                    p, share = test(nodes[i][:, 0], nodes[j], np.column_stack([base, *(nodes[k] for k in c), *([x] if b else [])]))
                    w[b] = max(w[b], p)
                    if r == 0:
                        far = max(far, abs(p - line[2 * b]), abs(share - line[4 + b]))
            far = max(far, abs(share - line[6 + b]))
        far = max(far, abs(w[0] - line[1]), abs(max(w) - line[3]))
    out["pairs"] = float(far)
    out["PC the same"] = bool(np.array_equal(graph(nodes, one), saved["pc"].astype(bool)))
    # shuffled leftovers in place of the F table
    rng, gap = np.random.default_rng(434434), 0
    Q = np.linalg.svd(np.eye(n) - base @ np.linalg.pinv(base))[0][:, : n - np.linalg.matrix_rank(base)]
    b = np.linalg.qr(Q.T @ x)[0]
    for i, line in zip(some, saved["brain"]):
        y = Q.T @ nodes[i][:, 0]
        many = np.column_stack([y, *(y[rng.permutation(len(y))] for _ in range(4000))])
        s = ((b.T @ many) ** 2).sum(0)
        gap = max(gap, abs((1 + (s[1:] >= s[0]).sum()) / 4001 - line[0]))
    out["shuffles against F, largest gap in p"] = float(gap)
    return g, name, out


def false_left(name):
    """False links left between two made-up variables with one brain measure in common, with fresh noise and other draws of the people."""
    fs = {r: i for i, r in enumerate(P["fs_rows"])}
    pool = np.array([i for i in range(len(P["rows"])) if P["held"][i] and P["rows"][i] in fs])
    measures = [m["name"] for m in json.loads((Path(__file__).parent / "../stage371/measures371.json").read_text())["measures"]]
    d = P["fs_y"][[fs[r] for r in P["rows"][pool]]]
    x, n = components(name, P["rows"][pool]), int(np.load(O / "local/known_main.npz")["n"])
    z, rng, hits = P["z"][pool], np.random.default_rng(987), []
    for _ in range(400):
        who = rng.choice(len(pool), n, replace=False)
        t = (z[who, 0] - z[who, 0].mean()) / z[who, 0].std()
        given = np.column_stack([np.ones(n), t, t * t, z[who, 1], x[who]])
        H = given @ np.linalg.pinv(given)
        for m in ("ST154SV", "ST37SV", "ST128SV", "ST29SV", "ST24TA", "ST61SV", "ST56SA"):
            c = score(d[who, measures.index(m)])[:, None]
            u, v = (np.sqrt(.3) * c + np.sqrt(.7) * rng.standard_normal((n, 25)) for _ in range(2))
            u, v = u - H @ u, v - H @ v
            r = (u * v).sum(0) / np.sqrt((u**2).sum(0) * (v**2).sum(0))
            left = n - np.linalg.matrix_rank(given) - 1
            hits.append(F.sf(r * r / (1 - r * r) * left, 1, left) < .05)
    return name, float(np.mean(hits))


with get_context("fork").Pool(a.jobs) as pool_:
    got = pool_.starmap(compare, [(g, n) for g in SETS for n in NAMES], 1)
    again = dict(pool_.map(false_left, NAMES, 1))
r = json.loads((O / "result.json").read_text())["known"]["main"]
mean = lambda k: np.mean([v for n, v in again.items() if n[0] == k])  # noqa: E731
out = {"people the same": all(o["people"] for *_, o in got), "brain, largest difference": max(o["brain"] for *_, o in got), "pairs, largest difference": max(o["pairs"] for *_, o in got),
       "PC graphs the same": f"{sum(o['PC the same'] for *_, o in got)} of {len(got)}", "shuffles against F": max(o["shuffles against F, largest gap in p"] for *_, o in got),
       "false links left": {k: [round(float(mean(k)), 4), round(float(np.mean(r["false"][k][0])), 4)] for k in "sngce"},
       "gaps in them": {p: [round(float(mean(p[0]) - mean(p[-1])), 4), round(v["gap"], 4)] for p, v in r["gaps"].items() if p[0] in "sngce" and p[-1] in "sngce"}}
out["ok"] = bool(out["people the same"] and max(out["brain, largest difference"], out["pairs, largest difference"]) < 1e-6 and all(o["PC the same"] for *_, o in got) and out["shuffles against F"] < .05
                 and max(abs(x - y) for x, y in out["gaps in them"].values()) < .02)
(O / "again.json").write_text(json.dumps(out, indent=1))
print("AGAIN", json.dumps(out))
