"""Stage 459: the 3 mm pack from the 2 mm bank and people.npz. Prints counts only.   python pack459.py WORK PACK"""
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter, map_coordinates

W, P = Path(sys.argv[1]), Path(sys.argv[2]); S = ("train", "val", "test"); say = lambda *x: print(*x, flush=True)
assert "BANK DONE" in (W / "bank.log").read_text()[-200:], "the bank isn't finished"
bank = {v: [np.load(W / f"bank_n4_96/{s}_{v}.npy", mmap_mode="r") for s in S] for v in ("t1", "flair")}
size = [len(x) for x in bank["t1"]]; where = [(k, i) for k, n in enumerate(size) for i in range(n)]
# RAS, 2 mm: axis 0 left-right, 1 back-front, 2 down-up. The 3 mm grid shares the box's centre.
c = (np.arange(64) - 31.5) * 1.5 + 47.5; grid = np.meshgrid(c, c, c, indexing="ij")


def at3(x, order=1): return map_coordinates(x, grid, order=order, mode="constant", cval=0., prefilter=False)  # noqa: E704


def one(k, i):
    r = []
    for v in ("t1", "flair"):
        x = np.asarray(bank[v][k][i], np.float32); r += [at3(gaussian_filter(x, .7)).astype(np.float32), at3((x != 0).astype(np.float32)) > .5]
    return r


def seen(k, i): return [np.packbits(m) for m in one(k, i)[1::2]]  # noqa: E704


J = Parallel(n_jobs=6, prefer="threads", return_as="generator")
z = np.load(W / "people.npz"); known = np.isfinite(z["age"]) & np.isfinite(z["sex"]) & np.isfinite(z["head"]); assert len(known) == len(where)
bits = list(J(delayed(seen)(*w) for w in where)); un = lambda b: np.unpackbits(b, count=64**3).astype(bool)  # noqa: E731
count = {v: sum(un(b[j]).astype(np.int32) for b in bits) for j, v in enumerate(("t1", "flair"))}
mask = (count["t1"] >= .95 * len(bits)) & (count["flair"] >= .95 * len(bits))
miss = np.array([[1 - un(b[j])[mask].mean() for j in (0, 1)] for b in bits]); bad = (miss > .1).any(1); use = np.flatnonzero(known & ~bad)
say("places", int(mask.sum()), "| left out: no age, sex or head size", int((~known).sum()), "| more than a tenth of the mask missing", int(bad.sum()), "| both", int((bad & ~known).sum()), "| people", len(use))
flat = np.flatnonzero(mask); ijk = np.array(np.unravel_index(flat, (64, 64, 64))).T
out = [np.lib.format.open_memmap(P / f"{n}.npy", mode="w+", dtype=np.float32, shape=(len(use), len(flat))) for n in ("T1", "FL")]
for r, x in enumerate(J(delayed(one)(*where[u]) for u in use)):
    out[0][r], out[1][r] = x[0].ravel()[flat], x[2].ravel()[flat]
[o.flush() for o in out]
mm = ((ijk - 31.5) * 3.)[:, [1, 2, 0]].astype(np.float32); np.save(P / "mm.npy", mm)
age, sex, head = z["age"][use], z["sex"][use], z["head"][use]; a = (age - age.mean()) / age.std()
meta = dict(scanner=z["scanner"][use], cov=np.c_[age, a**2, sex, head], cov_names=np.array(["age", "age centred and squared", "sex", "log head size"]), markers=z["markers"][use], marker_names=z["marker_names"], main=z["marker_names"][:4],
            extra=np.c_[age, sex, head, z["education"][use], z["bmi"][use]], extra_names=np.array(["age", "sex", "log head size", "education", "BMI"]), measures=z["measures"][use], group=z["group"][use])
np.savez(P / "meta.npz", **meta); np.save(W / "use.npy", use)

# checks
T, F = (np.load(P / f"{n}.npy", mmap_mode="r") for n in ("T1", "FL")); assert np.isfinite(T).all() and np.isfinite(F).all(); say("no missing numbers in the scans")
vol = np.zeros((64,) * 3); vol.ravel()[flat] = np.asarray(T).mean(0); like, first = [], []
for ax in range(3):  # the heads' midline is 1 mm beside the grid's centre plane, so the mirror plane may move by up to 2 mm, for every axis alike (first version: centre plane only, left-right .934)
    q = []
    for d in np.arange(-2, 2.1, .5):
        p = ijk.T.astype(float); p[ax] = 2 * (31.5 + d / 3) - p[ax]; on = map_coordinates(mask.reshape(vol.shape).astype(float), p, order=1) > .999
        q.append((float(np.corrcoef(vol.ravel()[flat][on], map_coordinates(vol, p, order=1)[on])[0, 1]), float(d)))
    like.append(round(max(q)[0], 3)); first.append((round(q[4][0], 3), max(q)[1]))
say("mean T1 against its mirror image, best plane within 2 mm: left-right", like[0], "| back-front", like[1], "| down-up", like[2], "| at the centre plane, and the best plane in mm", first); assert like[0] > .95 and like[0] > max(like[1:]) + .05
for r in np.random.default_rng().choice(len(use), 5, replace=False):
    x, u = one(*where[use[r]]), use[r]; good = np.array_equal(x[0].ravel()[flat], T[r]) and np.array_equal(x[2].ravel()[flat], F[r]) and meta["scanner"][r] == z["scanner"][u] and np.array_equal(meta["markers"][r], z["markers"][u], equal_nan=True) and np.array_equal(meta["measures"][r], z["measures"][u], equal_nan=True) and meta["cov"][r, 0] == z["age"][u] and meta["group"][r] == z["group"][u]; say("same" if good else "different")
mean = vol.ravel()[flat]; mid = (np.abs(mm[:, 2]) < 25) & (np.abs(mm[:, 0]) < 40) & (np.abs(mm[:, 1]) < 30); low = mid & (mean < np.quantile(mean[mid], .06)); b = np.asarray(T[:, low]).mean(1)
say("ventricle area (darkest 6% of the middle of the mean T1,", int(low.sum()), "places): age against its T1 brightness, r =", round(float(np.corrcoef(age, b)[0, 1]), 3), "(expected below 0)")
g = meta["group"]; cnt = np.array(sorted(Counter(meta["scanner"]).values())); have = np.isfinite(meta["markers"])
say("shapes", {k: v.shape for k, v in dict(T1=T, FL=F, mm=mm, **meta).items()}); say("groups", dict(Counter(g.tolist())))
say("markers: all / among the unseen177", {str(k): (int(have[:, j].sum()), int(have[g == "unseen177", j].sum())) for j, k in enumerate(meta["marker_names"])}, "| all four", int(have[:, :4].all(1).sum()))
say("scanner groups", len(cnt), "smallest, median, largest", int(cnt[0]), float(np.median(cnt)), int(cnt[-1]), "| people in groups of 5 or more", int(cnt[cnt >= 5].sum())); say("PACK DONE")
