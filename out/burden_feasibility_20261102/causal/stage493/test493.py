"""Stage 493: the new parts on made-up scans and numbers.   python test493.py"""
import numpy as np
import torch
from torch.nn import functional as F

import check476 as W
import check493 as N
import pairs476 as P
import pairs493 as T
import recount493 as R
import score481 as S

rng, ok = np.random.default_rng(493), []


def right(name, good, what=""):
    ok.append(bool(good))
    print(("ok   " if good else "WRONG ") + name, what, flush=True)


# --- the numbers of a scan
e = 24
g = np.indices((e,) * 3) - (e - 1) / 2
mask = ((g / np.array([8, 9.5, 7.5])[:, None, None, None]) ** 2).sum(0) < 1
filters = rng.normal(size=(12, 3, 3, 3)).astype(np.float32)
filters -= filters.mean((1, 2, 3), keepdims=True)
places = int(mask[::2, ::2, ::2].sum())
one = np.zeros(1, np.float32)
old = {"shape_0": np.array([e] * 3), "brain_0": np.flatnonzero(mask), "filters_0": filters}
x = np.zeros((3, 2 * e, 2 * e, 2 * e), np.float32)
big = np.kron(mask, np.ones((2, 2, 2), bool))
x[:] = np.where(np.roll(big, (-1, 0, -1), (0, 1, 2)), rng.normal(1, 1, x.shape), 0)
t = torch.from_numpy(x)[:, None]
small = F.avg_pool3d(T.lined_up(t), 2)
hand = np.stack([[x[1, max(0, 2 * i - 1):2 * i + 1, 2 * j:2 * j + 2, max(0, 2 * k - 1):2 * k + 1].sum() / 8 for k in range(e)] for i, j in ((0, 0), (9, 12), (15, 7))])
right("blocks begin one voxel early on the first and last axis", np.abs(hand - np.stack([small[1, 0, i, j].numpy() for i, j in ((0, 0), (9, 12), (15, 7))])).max() < 1e-6)
was = P.Random(dict(kind="random", shape=np.array([e] * 3), brain=np.flatnonzero(mask), filters=filters, average=one, spread=one + 1, middle=one, matrix=np.zeros((1, 1), np.float32)))
right("the first 13 are stage 476's own numbers of the averaged scan", torch.equal(T.Finer(T.bare(old, 0, 2 * e, ("2w",))).numbers(t), was.numbers(small)))
every = T.Finer(T.bare(old, 0, 2 * e, T.SETS["D"])).numbers(t).numpy()
right("34 numbers a place", every.shape == (3, 34 * places), every.shape)
by = np.stack([R.by_hand(q, np.flatnonzero(mask), (e,) * 3, filters) for q in x])
right("the same numbers from scipy, written from the rules", (np.abs(every - by) / every.std()).max() < 1e-4, f"{(np.abs(every - by) / every.std()).max():.1e}")
at = np.cumsum([0, *(T.PARTS[q] * places for q in T.SETS["D"])])
right("a set's numbers are the same alone", all(np.allclose(T.Finer(T.bare(old, 0, 2 * e, want)).numbers(t).numpy(), np.concatenate([every[:, at[T.SETS["D"].index(q)]:at[T.SETS["D"].index(q) + 1]] for q in want], 1), atol=1e-5) for want in T.SETS.values()))
fine = np.zeros((2 * e,) * 3, np.float32)
fine[...] = np.where(np.indices(fine.shape).sum(0) % 2 == 0, .5, -.5) * np.roll(big, (-1, 0, -1), (0, 1, 2))
new = T.Finer(T.bare(old, 0, 2 * e, T.SETS["D"])).numbers(t + torch.from_numpy(fine)[None, None]).numpy()
right("a chequerboard of 1 mm leaves the averaged scan's numbers alone and moves the others", np.abs(new - every)[:, :26 * places].max() < 1e-4 and np.abs(new - every)[:, 26 * places:].mean() > .05, f"{np.abs(new - every)[:, :26 * places].max():.1e}, {np.abs(new - every)[:, 26 * places:].mean():.2f}")

# --- the maths before the pairs choose
n, y = 40, rng.normal(size=(60, 13 * 50)).astype(np.float32) @ np.diag(rng.uniform(.5, 2, 13 * 50)).astype(np.float32) + 3
W.K.N_FIT = n
want = np.concatenate([np.clip(W.D.T.scaled(y[:, i:i + 50]), -W.K.CUT, W.K.CUT) for i in range(0, y.shape[1], 50)], 1)
z = y.copy()
mean, sd = N.scaled(z, n, 50)
right("equal spread, map by map, as stage 418", np.abs(z - want).max() < 1e-5)
parts = [N.products(z[:, :300], n), N.products(z[:, 300:], n)]
a, b = P.places(z, n), N.places(sum(q[1] for q in parts), np.concatenate([q[0] for q in parts]), n)
sign = np.sign((a["z"] * b["z"]).sum(0))
right("places from added products are stage 476's", np.abs(a["z"] - b["z"] * sign).max() < 1e-6 and np.allclose(a["size"], b["size"]) and np.allclose(a["middle"], b["middle"]))
turn = rng.normal(size=(len(b["size"]), 7))
right("the matrix for the card gives the same", np.abs((z - b["middle"].astype(np.float32)) @ P.matrix(z, n, b, turn) - b["z"] @ turn).max() < 1e-2 * np.abs(b["z"] @ turn).max())

# --- side by side at the same agreement
draws = 1001
flatpath = lambda agree, read: [{"agree": np.full(draws, q), **{k: np.full(draws, r) for k in S.PARTS}} for q, r in zip(agree, read)]
u, v = flatpath((.6, .7, .8), (.32, .31, .30)), flatpath((.65, .75, .85), (.30, .29, .28))
right("the one that agrees less is moved: .315 against .30", np.allclose(N.beside(u, v), .015) and np.allclose(N.beside(v, u), -.015))
right("out of reach is said", N.beside(flatpath((.1, .2), (.3, .3)), v) is None and N.more(None) == "CAN'T TELL" and N.adds(None) == "NOT SHOWN")
same = True
for _ in range(20):
    path = lambda: [{"agree": q, **{k: .33 - .05 * q + rng.normal(0, .002, draws) for k in S.PARTS}} for q in np.sort(rng.uniform(.4, .9, (7, draws)), 0)]
    p, q = path(), path()
    goal = [max(i, j) for i, j in zip(p[0]["agree"], q[0]["agree"])]
    r = R.C.reach(goal, p) - R.C.reach(goal, q)
    theirs, mine = N.beside(p, q), None if np.isnan(r[0]) or np.isnan(r).sum() > .01 * draws else R.C.between(r[~np.isnan(r)])
    same &= (theirs is None) == (mine is None) and (theirs is None or np.abs(np.subtract(theirs, mine)).max() < 1e-12)
right("both programs find the same difference", same)

# --- the words
same, seen = True, {}
for _ in range(30000):
    d = {}
    for k, wide in (("DA", .02), ("DC", .01)):
        v0, half = rng.normal(.008, wide), np.abs(rng.normal(0, wide / 2, 2))
        d[k] = None if rng.random() < .03 else (v0, v0 - half[0], v0 + half[1])
    w = {"1": N.more(d["DA"]), "2": N.adds(d["DC"])}
    w["what follows"] = N.follows(w["1"], w["2"])
    same &= w == R.said_of(d)
    for k, q in w.items():
        seen.setdefault(k, set()).add(q)
right("both programs say the same words, 30,000 made-up outcomes", same)
right("every word can be said", [len(seen[k]) for k in ("1", "2", "what follows")] == [3, 2, 4], str(seen))
print(f"{sum(ok)} of {len(ok)}" + (" ALL PASS" if all(ok) else " SOMETHING IS WRONG"))
