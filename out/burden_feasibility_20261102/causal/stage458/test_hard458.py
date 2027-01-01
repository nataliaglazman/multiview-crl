"""Made-up people and codes whose answer is known.   python test_hard458.py O ADNI   (bash trial458.sh O test)"""
import argparse
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

import hard458 as H
import numpy as np

O, A = Path(sys.argv[1]), Path(sys.argv[2])
H.ready(argparse.Namespace(o=O, adni=A, jobs=1, code=Path(H.__file__).resolve().parents[1]))
D, d, F, r = H.D, H.D.d, H.F, np.random.default_rng(0)
n_all, c = len(np.load(A / "stage384/ids.npy")), len(D.half)

# 1. people in another order in the files
with tempfile.TemporaryDirectory(dir=O) as t:
    t = Path(t)
    for f in ("stage330/joined", "stage406", "stage384"):
        (t / f).mkdir(parents=True)
    np.save(t / "stage384/ids.npy", np.load(A / "stage384/ids.npy"))
    with np.load(A / "stage330/joined/F16_s42.npz") as g:
        turn = {w: r.permutation(len(g[f"ids_{w}"])) for w in ("train", "val", "test")}
        np.savez(t / "stage330/joined/F16_s42.npz", **{f"{k}_{w}": g[f"{k}_{w}"][:, turn[w]] if k == "code" else g[f"{k}_{w}"][turn[w]] for k in ("code", "ids") for w in turn})
    turn = r.permutation(n_all)
    np.save(t / "stage406/ids.npy", np.load(A / "stage406/ids.npy")[turn])
    np.savez(t / "stage406/c42.npz", code=np.load(A / "stage406/c42.npz")["code"][:, turn])
    assert all(np.array_equal(F.numbers(t, net), F.numbers(A, net)) for net in ("C42", "c42"))

# 2. codes with a known answer. Six numbers that hold the causes; site and settings as they are in the cohort
fs = np.flatnonzero(d.fs)
y = H.causes(fs, np.column_stack([np.ones(len(fs)), H.B.labels(d, fs), *H.P.age_sex(fs)]))
signal = r.standard_normal((n_all, c))
signal[d.rows[fs]] = y
truth = signal @ r.standard_normal((c, 6))
truth = np.linalg.svd(truth - truth.mean(0), full_matrices=False)[0] * np.sqrt(n_all)
where = np.zeros(n_all, int)
where[d.rows] = d.lab_site
shift = r.standard_normal((where.max() + 1, 3))[where]


def basis(k):
    return np.linalg.qr(r.standard_normal((512, k)))[0]


def code(kind):
    """loud: the causes are the largest patterns. thin: 80 larger patterns of noise, the causes are spread over 300 small numbers, hidden from the first 60 patterns. scanner: large patterns that only the site moves, and noise."""
    out = []
    q = basis(512)
    spread = r.standard_normal((6, 300)) / np.sqrt(6)
    for _ in (0, 1):
        e = r.standard_normal((n_all, 512))
        if kind == "loud":
            x = np.column_stack([6 * truth, e[:, :506]])
        elif kind == "thin":
            x = np.column_stack([2.5 * e[:, :80], .15 * truth @ spread + .1 * e[:, 80:380], .1 * e[:, 380:]])
        else:
            x = np.column_stack([6 * (shift + .3 * e[:, :3]), e[:, 3:]])
        out.append(x @ q.T)
    return np.array(out)


codes = {k: code(k) for k in ("loud", "thin", "scanner")}


def nodes(cohort):
    """node_one's own sums on made-up codes."""
    keep = F.numbers, H.B.take, H.B.put
    got = {}
    F.numbers, D.d = (lambda _, net: codes[net]), cohort
    H.B.take = lambda path: {v: np.random.default_rng(1).standard_normal((len(cohort.rows), 60)) for v in ("T1", "FLAIR")}
    H.B.put = lambda path, **x: got.update({path.stem: x})
    for k in codes:
        H.node_one(argparse.Namespace(adni=A, o=O), k)
    F.numbers, H.B.take, H.B.put = keep
    D.d = d
    return got


D.nodes = nodes(d)
H.SHARE = .4  # a stronger cause than in the stage: an answer spread over hundreds of numbers is hard to find with any test
X = {k: [] for k in codes}
for i in range(int(sys.argv[3]) if len(sys.argv) > 3 else 40):
    use, q = H.people("613", i, 9)
    made = H.markers(use, q)
    U = {how: H.nulls(q, len(use) - H.B.span(made[how][0]).shape[1]) for how in H.SCANNER}
    for k in codes:
        X[k].append([H.looks(D.nodes[k], how, use, *made[how], U[how]) for how in H.SCANNER])
X = {k: np.array(v) for k, v in X.items()}  # rounds x hows x views x tests x markers
found = {k: v[:, 1, 0, :, : 2 * c].mean((0, 2)) for k, v in X.items()}
few, best = {k: v[: H.FEW].max() for k, v in found.items()}, {k: v[H.FEW :].max() for k, v in found.items()}
none = {k: v[..., 2 * c : 2 * c + H.NOISE].mean((0, 4)) for k, v in X.items()}
pulled = {k: v[..., 2 * c + H.NOISE :].mean((0, 4)) for k, v in X.items()}
print({k: np.round(v, 3).tolist() for k, v in found.items()})
assert best["thin"] > 2 * few["thin"], (few, best)
assert few["loud"] > .15 and best["loud"] > few["loud"] - .10, (few, best)
assert all(.015 < v[h, i, j] < .045 for v in none.values() for h in (0, 1) for i in range(3) for j in range(len(H.TESTS))), {k: (v[:, :3].min(), v[:, :3].max()) for k, v in none.items()}
inside, out = pulled["scanner"][0, :3].max(), pulled["scanner"][1, :3]
assert inside > .3 and out.mean() < .034 and out.max() < .045, (inside, out)

# 3. the cohort in another order, a shorter FreeSurfer list: the same people have the same causes and the same answers
turn, e, before = r.permutation(len(d.rows)), deepcopy(d), D.nodes
for k, v in vars(d).items():
    if isinstance(v, np.ndarray) and len(v) == len(d.rows) and k not in ("fs_rows", "fs_y"):
        setattr(e, k, v[turn])
keep = np.sort(r.permutation(len(d.fs_rows))[: round(.8 * len(d.fs_rows))])
e.fs_rows, e.fs_y = d.fs_rows[keep], d.fs_y[keep]
e.fs = np.isin(e.rows, e.fs_rows)
after = nodes(e)
for _ in range(3):
    u = np.sort(r.permutation(np.flatnonzero(e.fs))[:120])
    v = turn[u]
    assert np.array_equal(d.rows[v], e.rows[u])
    got = []
    for cohort, who, node in ((d, v, before), (e, u, after)):
        D.d = cohort
        base = H.beside(who, "scanner out")
        cause = H.causes(who, base)
        made = cause + np.random.default_rng(5).standard_normal(cause.shape)
        got.append((cause, [H.looks(node[k], "scanner out", who, base, made, H.nulls(np.random.default_rng(6), len(who) - H.B.span(base).shape[1])) for k in codes]))
    D.d = d
    assert np.allclose(got[0][0], got[1][0], atol=1e-8) and np.mean(np.array(got[0][1]) != np.array(got[1][1])) < 1e-3

# 4. the words
g = lambda gap, low, high, copies: {"gap": gap, "low": low, "high": high, "copies": copies}  # noqa: E731
assert H.word(g(.12, .01, .2, [.12] * 3), 1) == "HOLDS" and H.word(g(.06, .01, .2, [.06] * 3), 1) == "SMALLER, BUT THERE" and H.word(g(.12, -.01, .2, [.12] * 3), 1) == "DOESN'T HOLD"
assert H.word(g(-.12, -.2, -.01, [-.12] * 6), -1) == "HOLDS" and H.word(g(-.12, -.2, -.01, [-.3] * 4 + [.1] * 2), -1) == "DOESN'T HOLD" and H.word(g(.12, .01, .2, [.12] * 6), -1) == "DOESN'T HOLD"
f = lambda x: {k: round(float(v), 3) for k, v in x.items()}  # noqa: E731
print("TEST PASSED; few patterns", f(few), "all numbers", f(best), "scanner in, largest", round(float(inside), 3), "out: mean, largest", round(float(out.mean()), 4), round(float(out.max()), 4))
