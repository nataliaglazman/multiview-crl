"""Stage 254's reader and noise check on made-up data (fewer subjects than the real run): python test_core254.py"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage235"), str(HERE.parent / "stage212"), str(HERE.parent / "stage156")]
import core235 as K  # noqa: E402
import core254 as C  # noqa: E402
import crop_gate as G  # noqa: E402
import score212 as SC2  # noqa: E402

rng = np.random.default_rng(0)
n = 500
splits = K.outer_splits(n)


def block(lat=None, k=64):
    f = rng.standard_normal((n, k))
    return (f if lat is None else f + lat @ rng.standard_normal((lat.shape[1], k))) * np.arange(1, k + 1) ** -0.25


def centred(y):
    t = K.standardized_cols(y)
    r = [t[tr] for tr, _ in splits]
    return t, [x - x.mean(0) for x in r], [x.mean(0) for x in r]


def r2(t, p, cen):
    p = p.copy()
    for (_, te), c in zip(splits, cen):
        p[te] += c
    return 1 - ((t - p) ** 2).mean(0) / t.var(0)


assert len(C.TRIPLES) == 15 and len(set(C.TRIPLES)) == 15 and all(abs(sum(t) - 1) < 1e-12 for t in C.TRIPLES)

# G3: held to the old grid, even scaling and the box alone, N is core235's reader
lat = rng.standard_normal((n, 3))
y = np.column_stack([0.5 * lat[:, 0], np.sin(2 * lat[:, 1]), 0.0 * lat[:, 2]]) + rng.standard_normal((n, 3))
t, tt, cen = centred(y)
x = block(lat)
p0, i0 = K.reads_folds(x, tt, splits)
o = C.read_chain(x, None, {}, tt, splits, gammas=tuple(G.GRID["gamma"]), alphas=tuple(G.GRID["alpha"]), scalings=("even",))
d = max(np.abs(o["B"]["pred"] - p0).max(), np.abs(o["B"]["inner"] - i0).max())
assert d < 1e-6, d
print(f"N held to O's settings equals core235.reads_folds (largest difference {d:.1e})")

# arms: X with no whole-brain weight is B; each arm's choices contain the smaller arm's
few = dict(gammas=(1e-3, 3e-3), alphas=(0.1, 1.0, 10.0), scalings=("even",))
w, e1, e2 = block(), [block() for _ in range(3)], [block() for _ in range(3)]
o = C.read_chain(x, w, {"P": e1, "Y": e2}, tt, splits, **few)
o1 = C.read_chain(x, w, {}, tt, splits, triples=((1.0, 0.0, 0.0),), **few)
assert np.array_equal(o1["X"]["pred"], o["B"]["pred"])
assert (o["X"]["inner"] >= o["B"]["inner"]).all() and (o["P"]["inner"] >= o["X"]["inner"]).all() and \
    (o["Y"]["inner"] >= o["X"]["inner"]).all()
print("X with no whole-brain weight is B; P's and Y's choices contain X's, X's contain B's")

# a kernel of several blocks equals the weighted sum written out by hand
s, g, a, tr = o["P"]["picks"][0][0]
ks = [np.exp(-g * C.sq_dists(C.scaled(b, s))) for b in (x, w, *e1)]
k = tr[0] * ks[0] + tr[1] * ks[1] + tr[2] * (ks[2] + ks[3] + ks[4]) / 3
f_tr, f_te = splits[0]
hand = k[np.ix_(f_te, f_tr)] @ np.linalg.solve(k[np.ix_(f_tr, f_tr)] + a * np.eye(len(f_tr)), tt[0][:, 0])
assert np.abs(hand - o["P"]["pred"][f_te, 0]).max() < 1e-8
print("the joint kernel is the rules' weighted sum")

# where the target lives decides which arm reads it
hid = rng.standard_normal((n, 2))
th, tth, ch = centred(0.8 * hid + rng.standard_normal((n, 2)))
for arm, where in (("P", {"P": [block(), block(hid), block()], "Y": e2}), ("Y", {"P": e1, "Y": [block(hid), block(), block()]})):
    o = C.read_chain(x, w, where, tth, splits, **few)
    r = {q: r2(th, o[q]["pred"], ch).mean() for q in o}
    other = "Y" if arm == "P" else "P"
    assert r[arm] > 0.15 and r["X"] < 0.03 and r[other] < 0.03, r
    print(f"a target held only by {arm}'s extra blocks: " + ", ".join(f"{q} {v:+.3f}" for q, v in r.items()))

# left and right in two boxes: a box per measure reads both, one box per group does not
side = rng.standard_normal((n, 2))
ts, tts, cs = centred(side + rng.standard_normal((n, 2)))
rs = [C.read_chain(block(side[:, [c]]), None, {}, tts, splits, **few)["B"] for c in (0, 1)]
p, picks = C.chosen([r["pred"] for r in rs], [r["inner"] for r in rs], splits)
assert all(row == [0, 1] for row in picks) and r2(ts, p, cs).min() > 0.2
pg, _ = K.chosen([0, 1], {i: r["pred"] for i, r in enumerate(rs)}, {i: r["inner"] for i, r in enumerate(rs)}, splits, [0, 1],
                 [np.ones(2)] * 5)
# the folds may disagree on the group's box, so each measure can read a little; together they lose about half
assert r2(ts, pg, cs).mean() < 0.7 * r2(ts, p, cs).mean()
print(f"left and right: a box per measure reads {r2(ts, p, cs).round(2)}, one box per group {r2(ts, pg, cs).round(2)}")

# the group's read and the rule's words
idx = rng.integers(0, n, n)
wt = np.array([0.5, 2.0, 1.0])
for i in (None, idx):
    assert abs(C.group_read(t, p0, [0, 1, 2], wt, i) - SC2.read_of(t, p0, [0, 1, 2], wt, i)) < 1e-12
assert C.r254b((.03, .01, .05), (.02, .001, .04), .02) == "the middle scales add"
assert C.r254b((.03, .01, .05), (.02, -.001, .04), .02) == "more of the brain, not scale"
assert C.r254b((.01, .001, .019), (.02, .01, .04), .02) == "no gain of m"
assert C.r254b((.015, -.01, .04), (0, 0, 0), .02) == C.r254b((.03, -.01, .06), (0, 0, 0), .02) == "unresolved"
assert C.r254b((-.03, -.05, -.01), (0, 0, 0), .02) == "no gain of m"
print("group_read equals score212.read_of; R254b's words as written")
print("all pass")
